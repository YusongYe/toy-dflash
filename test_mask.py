"""Check that masked batched anchors match per-anchor sliced context.

Training feeds one shared context plus an attention mask, while eval slices the
context down to the prefix. Those two paths must agree or the drafter would be
trained on a different task than it is used for.
"""
import torch

from toy_dflash import ToyDFlash

torch.manual_seed(0)

HIDDEN, LAYERS, BLOCK, HEADS, SEQ, VOCAB = 64, 2, 4, 4, 12, 50

model = ToyDFlash(HIDDEN, LAYERS, BLOCK, draft_layers=2, heads=HEADS)
model.eval().double()

emb = torch.randn(VOCAB, HIDDEN, dtype=torch.float64)
hs = torch.randn(1, LAYERS, SEQ, HIDDEN, dtype=torch.float64)
anchors = [3, 7, SEQ - 1]
anchor_ids = torch.tensor([5, 9, 2])

with torch.inference_mode():
    batched = model(anchor_ids, hs, emb, torch.tensor(anchors))
    for i, a in enumerate(anchors):
        single = model(anchor_ids[i:i + 1], hs[:, :, :a + 1], emb)
        gap = (batched[i] - single[0]).abs().max().item()
        print(f"anchor {a:2d}  max abs diff {gap:.3e}")
        assert gap < 1e-9, f"masked path disagrees with sliced path at {a}"

print("MASK EQUIVALENCE OK")
