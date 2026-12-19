"""Measure checkpoint gradients on the first validation batch, without updating weights."""

import torch, json
from pathlib import Path
from model import Model
from corpus import load, batch


def probe(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    c = state["config"]
    m = Model(c).eval()
    m.load_state_dict(state["model"])
    _, val, _ = load(c)
    x, y = batch(c, val, torch.arange(c["batch"]) * (1 if c["vision"] else c["length"]))
    stats = {}

    def capture(key):
        def hook(module, args, output):
            z = args[0].detach()
            rms = z.square().mean((0, 1)).sqrt()
            stats[key] = dict(
                rms=rms.tolist(),
                silent=(rms < 1e-6).nonzero().flatten().tolist(),
                unstable=((rms > 100) | ~rms.isfinite()).nonzero().flatten().tolist(),
            )

        return hook

    for i, b in enumerate(m.blocks):
        b.down.register_forward_hook(capture(str(i)))
    loss = torch.nn.functional.cross_entropy(m(x).flatten(0, -2), y.flatten())
    loss.backward()
    for i, b in enumerate(m.blocks):
        stats[str(i)]["grad"] = float(
            torch.stack(
                [p.grad.square().sum() for p in b.parameters() if p.grad is not None]
            )
            .sum()
            .sqrt()
        )
    path.with_name("probe.json").write_text(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for p in Path("runs").glob("*/last.pt"):
        probe(p)
