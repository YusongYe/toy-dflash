from __future__ import annotations

import argparse
import gc
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
ART = Path("artifacts")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def check_mps() -> None:
    if DEVICE.type != "mps":
        raise RuntimeError("MPS unavailable. Use native arm64 Python on Apple Silicon.")


def load_target(hidden: bool = False):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.config.output_hidden_states = hidden
    model.eval().requires_grad_(False).to(DEVICE)
    return tok, model


def chat_ids(tok, prompt: str) -> torch.Tensor:
    out = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_tensors="pt",
    )
    # transformers>=5 returns a BatchEncoding here, older versions a tensor.
    return out if isinstance(out, torch.Tensor) else out["input_ids"]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def parse_layers(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


@torch.inference_mode()
def generate_cmd(args):
    check_mps()
    ART.mkdir(exist_ok=True)
    tok, model = load_target()
    rows = read_jsonl(Path(args.prompts))
    out = []

    for row in tqdm(rows, desc="Generate on-policy responses"):
        pids = chat_ids(tok, row["prompt"]).to(DEVICE)
        gen = model.generate(
            pids,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.eos_token_id,
        )
        rids = gen[0, pids.shape[1]:].cpu().tolist()
        if rids:
            out.append({
                "prompt": row["prompt"],
                "response": tok.decode(rids, skip_special_tokens=True),
                "prompt_ids": pids[0].cpu().tolist(),
                "response_ids": rids,
            })

    with Path(args.output).open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(out)} samples to {args.output}")


@torch.inference_mode()
def cache_cmd(args):
    check_mps()
    layers = parse_layers(args.layers)
    _, model = load_target(hidden=True)
    rows = read_jsonl(Path(args.input))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for i, row in enumerate(tqdm(rows, desc="Cache target hidden states")):
        ids = (row["prompt_ids"] + row["response_ids"])[:args.max_seq_len]
        response_start = min(len(row["prompt_ids"]), len(ids))
        if len(ids) - response_start < args.min_response_tokens:
            continue

        x = torch.tensor([ids], device=DEVICE)
        result = model(x, use_cache=False, output_hidden_states=True)
        if max(layers) >= len(result.hidden_states):
            raise ValueError("Selected target layer is out of range.")

        selected = torch.stack(
            [result.hidden_states[j][0] for j in layers],
            dim=0,
        ).half().cpu()

        name = f"sample_{i:05d}.pt"
        torch.save({
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "response_start": response_start,
            "selected": selected,
            "layers": layers,
            "hidden_size": selected.shape[-1],
        }, out_dir / name)
        manifest.append({"path": name, "num_tokens": len(ids),
                         "response_start": response_start})

    (out_dir / "manifest.json").write_text(
        json.dumps({"model": MODEL, "layers": layers, "samples": manifest},
                   indent=2),
        encoding="utf-8",
    )
    print(f"Cached {len(manifest)} samples in {out_dir}")


class Projector(nn.Module):
    def __init__(self, hidden: int, target_layers: int):
        super().__init__()
        self.proj = nn.Linear(hidden * target_layers, hidden, bias=False)
        self.norm = nn.RMSNorm(hidden)

    def forward(self, hs):
        # hs: [B, LAYERS, SEQ, H]
        b, l, s, h = hs.shape
        x = hs.permute(0, 2, 1, 3).reshape(b, s, l * h)
        return self.norm(self.proj(x))


class DraftLayer(nn.Module):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.qn = nn.RMSNorm(hidden)
        self.kvn = nn.RMSNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.mn = nn.RMSNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 4, bias=False),
            nn.SiLU(),
            nn.Linear(hidden * 4, hidden, bias=False),
        )

    def forward(self, x, context, attn_mask=None):
        # Non-causal block attention with target context injected into K/V.
        q = self.qn(x)
        kv = self.kvn(torch.cat([context, x], dim=1))
        y, _ = self.attn(q, kv, kv, attn_mask=attn_mask, need_weights=False)
        x = x + y
        return x + self.mlp(self.mn(x))


class ToyDFlash(nn.Module):
    def __init__(self, hidden: int, target_layers: int,
                 block_size: int, draft_layers: int, heads: int):
        super().__init__()
        self.block_size = block_size
        self.heads = heads
        self.projector = Projector(hidden, target_layers)
        self.mask = nn.Parameter(torch.randn(hidden) * 0.02)
        self.pos = nn.Embedding(block_size, hidden)
        self.fuse = nn.Linear(hidden * 2, hidden, bias=False)
        self.layers = nn.ModuleList(
            [DraftLayer(hidden, heads) for _ in range(draft_layers)]
        )
        self.norm = nn.RMSNorm(hidden)

    def context_mask(self, anchor_pos, seq_len):
        # True marks a forbidden key. Anchor at position a may only read
        # target context 0..a, so one shared context serves many anchors.
        b = anchor_pos.shape[0]
        pos = torch.arange(seq_len, device=anchor_pos.device)
        blocked = pos.unsqueeze(0) > anchor_pos.unsqueeze(1)
        blocked = blocked.unsqueeze(1).expand(b, self.block_size, seq_len)
        in_block = torch.zeros(
            b, self.block_size, self.block_size,
            dtype=torch.bool, device=anchor_pos.device,
        )
        full = torch.cat([blocked, in_block], dim=2)
        return full.repeat_interleave(self.heads, dim=0)

    def forward(self, anchor_ids, selected_hs, embedding_weight,
                anchor_pos=None):
        # selected_hs: [1, LAYERS, SEQ, H] shared by every anchor in the batch.
        context = self.projector(selected_hs)
        b = anchor_ids.shape[0]
        if context.shape[0] == 1 and b > 1:
            context = context.expand(b, -1, -1)

        # The target state at the anchor is the single most informative input,
        # so feed it directly instead of making attention retrieve it: context
        # carries no positional signal to locate the anchor with.
        if anchor_pos is None:
            idx = torch.full((b,), context.shape[1] - 1,
                             dtype=torch.long, device=context.device)
        else:
            idx = anchor_pos
        anchor_state = context[torch.arange(b, device=context.device), idx]

        anchor = F.embedding(anchor_ids, embedding_weight).unsqueeze(1)
        masks = self.mask.view(1, 1, -1).expand(b, self.block_size - 1, -1)
        x = torch.cat([anchor, masks], dim=1)
        x = self.fuse(torch.cat(
            [x, anchor_state.unsqueeze(1).expand(-1, self.block_size, -1)],
            dim=-1,
        ))
        pos = torch.arange(self.block_size, device=x.device)
        x = x + self.pos(pos).unsqueeze(0)

        attn_mask = None
        if anchor_pos is not None:
            attn_mask = self.context_mask(anchor_pos, context.shape[1])
        for layer in self.layers:
            x = layer(x, context, attn_mask)
        # Slot 0 is the confirmed anchor, so only the proposal slots need logits.
        return F.linear(self.norm(x[:, 1:]), embedding_weight)


def decayed_loss(logits, labels, gamma):
    b, p, v = logits.shape
    ce = F.cross_entropy(logits.reshape(b * p, v), labels.reshape(-1),
                         reduction="none").reshape(b, p)
    weights = torch.exp(
        -torch.arange(p, device=logits.device, dtype=ce.dtype) / gamma
    )
    loss = (ce * weights).sum() / (weights.sum() * b)

    hit = logits.argmax(-1).eq(labels).detach()
    # Verification stops at the first miss, so the longest correct prefix is
    # what acceptance length will actually be.
    accepted = hit.float().cumprod(dim=1).sum(dim=1).mean()
    acc = hit.float().mean(0).cpu().tolist()
    return loss, acc, float(accepted.cpu())


def copy_embedding_to_mps():
    # Load target briefly on CPU, copy tied embedding, release full target.
    target = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    w = target.get_input_embeddings().weight.detach().float().cpu().clone()
    del target
    gc.collect()
    return w.to(DEVICE)


def train_cmd(args):
    check_mps()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    cache_dir = Path(args.cache_dir)
    manifest = json.loads(
        (cache_dir / "manifest.json").read_text(encoding="utf-8")
    )
    samples = [
        x for x in manifest["samples"]
        if x["num_tokens"] - x["response_start"] >= args.block_size
    ]
    if not samples:
        raise RuntimeError("No sample is long enough for this block size.")

    first = torch.load(cache_dir / samples[0]["path"], map_location="cpu",
                       weights_only=True)
    hidden = int(first["hidden_size"])
    target_layers = len(first["layers"])
    embedding = copy_embedding_to_mps()
    embedding.requires_grad_(False)

    model = ToyDFlash(hidden, target_layers, args.block_size,
                      args.draft_layers, args.heads).float().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    history = []

    total_steps = args.epochs * math.ceil(len(samples) / args.grad_accum)
    warmup = max(1, int(total_steps * 0.05))

    def lr_scale(step):
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(samples)
        total = 0.0
        acc_sum = torch.zeros(args.block_size - 1)
        accept_sum = 0.0
        opt.zero_grad(set_to_none=True)

        for step, meta in enumerate(tqdm(samples, desc=f"Epoch {epoch}"), 1):
            item = torch.load(cache_dir / meta["path"], map_location="cpu",
                              weights_only=True)
            ids = item["input_ids"]
            start = int(item["response_start"])

            # Every response position is a valid anchor and its target hidden
            # states are already cached, so train on many of them per step.
            choices = list(range(start, ids.numel() - args.block_size + 1))
            if not choices:
                continue
            random.shuffle(choices)
            anchors = sorted(choices[:args.anchors_per_sample])

            anchor_pos = torch.tensor(anchors, dtype=torch.long)
            anchor_ids = ids[anchor_pos].to(DEVICE)
            labels = torch.stack(
                [ids[a + 1:a + args.block_size] for a in anchors]
            ).to(DEVICE)
            hs = item["selected"].unsqueeze(0).float().to(DEVICE)

            logits = model(anchor_ids, hs, embedding, anchor_pos.to(DEVICE))
            loss, acc, accepted = decayed_loss(logits, labels, args.gamma)
            (loss / args.grad_accum).backward()

            if step % args.grad_accum == 0 or step == len(samples):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            total += float(loss.detach().cpu())
            acc_sum += torch.tensor(acc)
            accept_sum += accepted

        record = {
            "epoch": epoch,
            "loss": total / len(samples),
            "position_accuracy": (acc_sum / len(samples)).tolist(),
            "expected_accept_length": accept_sum / len(samples),
            "lr": sched.get_last_lr()[0],
        }
        history.append(record)
        print(json.dumps(record, indent=2))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "model": MODEL,
            "hidden": hidden,
            "target_layers": target_layers,
            "layer_ids": first["layers"],
            "block_size": args.block_size,
            "draft_layers": args.draft_layers,
            "heads": args.heads,
        },
    }, output)
    output.with_name("training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Saved {output}")


@torch.inference_mode()
def greedy_target(target, ids, max_new, eos):
    out = ids.clone()
    for _ in range(max_new):
        nxt = target(out, use_cache=False).logits[:, -1].argmax(
            -1, keepdim=True
        )
        out = torch.cat([out, nxt], 1)
        if int(nxt.item()) == eos:
            break
    return out


@torch.inference_mode()
def greedy_spec(target, draft, ids, layers, max_new, eos):
    out = ids.clone()
    created = accepted_total = rounds = 0
    emb = target.get_input_embeddings().weight

    while created < max_new:
        anchor = target(out, use_cache=False).logits[:, -1].argmax(
            -1, keepdim=True
        )
        out = torch.cat([out, anchor], 1)
        created += 1
        if int(anchor.item()) == eos or created >= max_new:
            break

        ctx = target(out, use_cache=False, output_hidden_states=True)
        selected = torch.stack(
            [ctx.hidden_states[j][0] for j in layers], 0
        ).unsqueeze(0)

        proposals = draft(anchor[:, 0], selected, emb).argmax(-1)
        n = proposals.shape[1]
        combined = torch.cat([out, proposals], 1)
        verify = target(combined, use_cache=False).logits
        base = out.shape[1]
        target_pred = verify[:, base - 1:base - 1 + n].argmax(-1)
        matches = target_pred.eq(proposals)

        accepted = 0
        for j in range(n):
            if bool(matches[0, j]):
                accepted += 1
            else:
                break

        room = max_new - created
        add = min(accepted, room)
        hit_eos = False
        if add:
            chunk = proposals[:, :add]
            eos_at = (chunk[0] == eos).nonzero()
            if eos_at.numel():
                # An accepted proposal ended the sequence, so stop right there
                # instead of decoding past EOS.
                add = int(eos_at[0]) + 1
                chunk = proposals[:, :add]
                hit_eos = True
            out = torch.cat([out, chunk], 1)
            created += add
            accepted_total += add
        rounds += 1

        if hit_eos or created >= max_new:
            break
        if accepted < n:
            correction = target_pred[:, accepted:accepted + 1]
            out = torch.cat([out, correction], 1)
            created += 1
            if int(correction.item()) == eos:
                break
        else:
            bonus = verify[:, -1].argmax(-1, keepdim=True)
            out = torch.cat([out, bonus], 1)
            created += 1
            if int(bonus.item()) == eos:
                break

    return out, {
        "draft_rounds": rounds,
        "accepted_proposals": accepted_total,
        "average_accepted_proposals_per_round":
            accepted_total / rounds if rounds else 0.0,
    }


def eval_cmd(args):
    check_mps()
    tok, target = load_target(hidden=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    c = ckpt["config"]

    draft = ToyDFlash(
        c["hidden"], c["target_layers"], c["block_size"],
        c["draft_layers"], c["heads"]
    ).half().to(DEVICE)
    draft.load_state_dict(ckpt["state_dict"])
    draft.eval()

    if args.prompts:
        pool = [r["prompt"] for r in read_jsonl(Path(args.prompts))]
        prompts = pool[:args.num_prompts]
    else:
        prompts = [args.prompt]

    identical_count = 0
    accepted_total = rounds_total = 0

    for text in tqdm(prompts, desc="Evaluate"):
        prompt = chat_ids(tok, text).to(DEVICE)
        baseline = greedy_target(target, prompt, args.max_new_tokens,
                                 tok.eos_token_id)
        speculative, stats = greedy_spec(
            target, draft, prompt, c["layer_ids"], args.max_new_tokens,
            tok.eos_token_id
        )
        a = baseline[0, prompt.shape[1]:]
        b = speculative[0, prompt.shape[1]:]
        identical = torch.equal(a, b)
        identical_count += int(identical)
        accepted_total += stats["accepted_proposals"]
        rounds_total += stats["draft_rounds"]

        if len(prompts) == 1:
            print("\n=== Target-only ===")
            print(tok.decode(a, skip_special_tokens=True))
            print("\n=== Toy DFlash ===")
            print(tok.decode(b, skip_special_tokens=True))
        elif not identical:
            print(f"\nMISMATCH on prompt: {text}")

    print(json.dumps({
        "prompts": len(prompts),
        "outputs_identical": f"{identical_count}/{len(prompts)}",
        "lossless": identical_count == len(prompts),
        "draft_rounds": rounds_total,
        "accepted_proposals": accepted_total,
        "average_accepted_proposals_per_round":
            accepted_total / rounds_total if rounds_total else 0.0,
    }, indent=2))


def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--prompts", default="prompts.jsonl")
    g.add_argument("--output", default="artifacts/on_policy.jsonl")
    g.add_argument("--max-new-tokens", type=int, default=192)
    g.set_defaults(fn=generate_cmd)

    c = sub.add_parser("cache")
    c.add_argument("--input", default="artifacts/on_policy.jsonl")
    c.add_argument("--output-dir", default="artifacts/cache")
    c.add_argument("--layers", default="7,14,21,28")
    c.add_argument("--max-seq-len", type=int, default=384)
    c.add_argument("--min-response-tokens", type=int, default=12)
    c.set_defaults(fn=cache_cmd)

    t = sub.add_parser("train")
    t.add_argument("--cache-dir", default="artifacts/cache")
    t.add_argument("--output", default="artifacts/toy_dflash.pt")
    t.add_argument("--block-size", type=int, default=4)
    t.add_argument("--draft-layers", type=int, default=2)
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--gamma", type=float, default=3.0)
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--anchors-per-sample", type=int, default=24)
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(fn=train_cmd)

    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", default="artifacts/toy_dflash.pt")
    e.add_argument("--prompt",
                   default="Explain KV cache in two short paragraphs.")
    e.add_argument("--prompts", default=None,
                   help="JSONL of prompts; averages acceptance over them.")
    e.add_argument("--num-prompts", type=int, default=8)
    e.add_argument("--max-new-tokens", type=int, default=48)
    e.set_defaults(fn=eval_cmd)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)
