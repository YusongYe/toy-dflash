# Toy DFlash: runs entirely on an Apple Silicon Mac

This project uses **Qwen3-0.6B + PyTorch MPS** to do the following on a single Mac:

1. have the target model generate on-policy responses;
2. cache multi-layer target hidden states;
3. train a 2-layer block-parallel drafter;
4. run greedy verification with the target;
5. check that the speculative output is byte-for-byte identical to target-only greedy decoding.

It keeps the core ideas of DFlash:

- a `[anchor, MASK, MASK, ...]` block input
- non-causal attention within the block
- target context injected into every draft layer
- the target hidden state at the anchor fused directly into the input
- the whole block predicted in parallel in one forward pass
- position-decayed cross-entropy
- the target accepts the longest correct prefix

This is not a production implementation: there is no KV-cache reuse, FlashAttention, continuous batching, or vLLM integration. The goal is to understand the algorithm, not to reproduce the paper's speedups.

## 1. Setup

If the repo already has a `.venv`, just activate it instead of rebuilding:

```bash
cd toy_dflash_mac
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Starting from scratch:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Check MPS. This must print `True`:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

`PYTORCH_ENABLE_MPS_FALLBACK` only applies to the current terminal window, so a new window needs `source` and `export` again. It is a safety net: a training step was measured to complete in strict mode (with the variable unset) at identical speed, which means no operator is silently falling back to the CPU.

## 2. Run everything

```bash
bash run_all.sh
```

The first run downloads `Qwen/Qwen3-0.6B`, about 1.5GB. The full pipeline takes roughly 25 minutes on an M-series chip.

---

# Training the draft model, step by step

The four stages must run in order, since each one consumes the previous stage's output. Below is what each step does, how long it takes, and which number to watch.

## Step 1: generate on-policy training data

```bash
python toy_dflash.py generate
```

The target model samples its own responses (temperature 0.7) to the 133 prompts in `prompts.jsonl` and writes them to `artifacts/on_policy.jsonl`.

**Why not use an existing corpus.** What the drafter has to predict is **what the target itself would output**, not "how a human would write it". Training on human-written text creates a train/serve distribution mismatch: the distribution the drafter learns does not match the one it is verified against, so acceptance ends up systematically low. Letting the target generate its own training targets removes that gap.

Takes about 9 minutes (133 prompts × 192 tokens). It prints `Saved 133 samples to ...` when done.

## Step 2: cache target hidden states

```bash
python toy_dflash.py cache
```

Runs one target forward pass per sample, extracts the hidden states from layers 7/14/21/28, and stores them as `artifacts/cache/sample_*.pt`.

**Why cache this separately.** The hidden states are the drafter's input, and the target is completely frozen during training, so the hidden state at a given position is identical in every epoch. Precomputing them means all 60 epochs run without a single target forward pass, leaving only the drafter itself in the training loop.

Takes about 13 seconds and roughly 214 MB of disk.

## Step 3: train the drafter

```bash
python toy_dflash.py train
```

Takes about 15 minutes (60 epochs × roughly 15 seconds). Produces `artifacts/toy_dflash.pt` and `artifacts/training_history.json`.

### What one training example looks like

Pick any position `a` in the response as the **anchor** (the last confirmed token). The drafter has to predict the next `block_size - 1` tokens in parallel:

```text
input block:     [anchor,  MASK,   MASK  ]
prediction targets:       ids[a+1] ids[a+2] ids[a+3]
visible context: target hidden states at positions 0..a
```

Three signals enter the model: the anchor token's embedding, the target hidden state at the anchor (concatenated into every slot via `self.fuse`), and the full target context over 0..a (through attention). The MASK slots are non-causal with respect to each other, because the entire block has to come out of a single forward pass.

### Loss function

Position-decayed cross-entropy: position `j` gets weight `exp(-j / gamma)`. Later positions get less weight because verification only accepts the **longest correct prefix** — if the first token is wrong, getting the rest right is worthless. So the gradient budget goes to the earlier positions first.

### What to watch each epoch

```json
{
  "epoch": 60,
  "loss": 0.569,
  "position_accuracy": [0.971, 0.893, 0.701],
  "expected_accept_length": 2.505,
  "lr": 0.0
}
```

- `position_accuracy`: per-position accuracy within the block. **The first number matters most** — it is the ceiling on acceptance. The decline after it is normal, since positions further out are harder to guess.
- `expected_accept_length`: expected acceptance length computed under the "longest correct prefix" rule, capped at `block_size - 1` (3 by default). This is the training-time signal closest to the final metric.
- `loss`: random guessing is `ln(151936) ≈ 11.9`. If it stalls around 8, the model is essentially not learning.

**Note that these are all training-set numbers and will be well above held-out.** 133 samples over 60 epochs inevitably overfits.

## Step 4: verify losslessness and measure acceptance

```bash
python toy_dflash.py eval --prompts eval_prompts.jsonl --num-prompts 8
```

Measured on the held-out `eval_prompts.jsonl` (these prompts were not used in training), taking about 32 seconds:

```json
{
  "prompts": 8,
  "outputs_identical": "8/8",
  "lossless": true,
  "average_accepted_proposals_per_round": 0.96
}
```

The two numbers are fundamentally different in kind:

- **`lossless` is the correctness metric and must be `true`.** It means speculative decoding reproduced target-only greedy decoding token for token. If this does not hold, no amount of acceptance matters.
- **`average_accepted_proposals_per_round` is the efficiency metric**, capped at 3.

To see the actual output text, use single-prompt mode:

```bash
python toy_dflash.py eval --prompt "Explain KV cache in two short paragraphs."
```

## Reference results

| Setting | loss | position accuracy | accept length |
|---|---|---|---|
| training set, 60 epochs | 0.57 | 0.97 / 0.89 / 0.70 | 2.50 |
| held-out, 8 prompts | — | — | 0.96 |

2.50 on the training set versus 0.96 held-out is a wide gap, which says the current bottleneck is **data volume**: 133 samples cannot support 60 epochs.

---

## 3. Default configuration

```text
Target: Qwen/Qwen3-0.6B
Selected hidden layers: 7,14,21,28
Block size: 4
Proposal tokens per round: 3
Draft layers: 2
Epochs: 60
Anchors per sample per step: 24
Training samples: 133 prompts
```

## 4. Tuning in progress
