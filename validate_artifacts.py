import json
from pathlib import Path
import torch
from api import results, generate
from model import Model


def validate():
    torch.set_num_threads(1)
    rows = results()
    count = 0
    for name, r in rows.items():
        if not name.startswith(("ln-", "dyt-", "rms-", "adaptive-", "ab-", "cifar")):
            continue
        p = Path("runs") / name
        state = torch.load(p / "last.pt", weights_only=True, map_location="cpu")
        assert state["config"] == r["config"] and state["history"] == r["history"]
        m = Model(state["config"])
        m.load_state_dict(state["model"])
        assert len(r["bench"]) == (2 if r["config"]["vision"] else 4)
        assert len(r["probe"]) == r["config"]["depth"]
        for b in r["bench"]:
            assert len(b["samples"]) == 10 and all(t["rate"] > 0 for t in b["samples"])
        if r["config"]["vision"]:
            assert 0 <= r["metrics"]["accuracy"] <= 1
        count += 1
    assert count == 35, count
    json.dumps(rows, allow_nan=False)
    assert generate("dyt-1", "The ").startswith("The ")
    print("Validated", count, "run bundles and generation")


if __name__ == "__main__":
    validate()
