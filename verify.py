from pathlib import Path
import json, tempfile
from train import run


def verify():
    sets = [
        set(Path("data/wiki2." + s).read_bytes().splitlines())
        for s in ["train", "test", "val"]
    ]
    assert sum(map(len, sets)) == len(set.union(*sets))
    base = json.load(open("pilot.json"))
    for seed in range(1, 4):
        for n in ["ln", "rms", "dyt", "adaptive"]:
            p = Path(f"runs/{n}-{seed}")
            result = json.loads((p / "result.json").read_text())
            assert result["config"] == dict(base, seed=seed, norm=n)
            assert len(result["history"]) == base["steps"]
            samples = json.loads((p / "bench.json").read_text())
            assert len(samples) == 4 and all(len(b["samples"]) == 10 for b in samples)
    with tempfile.TemporaryDirectory() as tmp:
        old = json.load(open("runs/dyt-1/result.json"))
        new = run(base, tmp)
        for a, b in zip(old["history"], new["history"]):
            a.pop("seconds")
            b.pop("seconds")
            assert a == b
        assert old["metrics"]["test"] == new["metrics"]["test"]
    print("Verified", list(map(len, sets)))


if __name__ == "__main__":
    verify()
