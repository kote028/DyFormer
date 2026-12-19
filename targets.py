"""Matched primary benchmarks and paired fixed-scale control, separate from runs/."""

import json, sys, subprocess
from pathlib import Path

names = {"ln": "LayerNorm", "rms": "RMSNorm", "dyt": "DyT", "fixed": "Fixed α"}
base = json.loads(Path("pilot.json").read_text())


def worker(device, norm, seed):
    import resource, tempfile, torch
    from train import run
    from model import Model
    from bench import measure

    c = dict(base, device=device, norm=norm, seed=seed, alpha=0.5)
    with tempfile.TemporaryDirectory() as tmp:
        result = run(c, tmp)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        state = torch.load(Path(tmp) / "last.pt", map_location="cpu", weights_only=True)
    m = Model(c).to(device).eval()
    m.load_state_dict(state["model"])
    prompt = torch.randint(256, (1, 8), generator=torch.Generator().manual_seed(0)).to(
        device
    )
    result["benchmark"] = measure(m, prompt)
    result["rss_mib"] = rss
    result["hardware"] = (
        torch.cuda.get_device_name()
        if device == "cuda"
        else next(
            s.split(":")[-1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        )
    )
    result["torch"] = str(torch.__version__)
    if device == "cpu" and (norm != "fixed" or seed == 1):
        old = "ab-norm-fixed" if norm == "fixed" else f"{norm}-{seed}"
        saved = json.loads((Path("runs") / old / "result.json").read_text())
        for k in ("train", "test", "val", "peak_grad"):
            assert saved["metrics"][k] == result["metrics"][k], k
    out = Path("targets") / device
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{norm}-{seed}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(device)
    if len(sys.argv) == 4:
        worker(device, sys.argv[2], int(sys.argv[3]))
    else:
        subprocess.run(["sha256sum", "-c", "cache.sha256"], check=True)
        for seed in (1, 2, 3):
            order = list(names)[:3]
            i = seed - 1
            for norm in order[i:] + order[:i] + ["fixed"]:
                subprocess.run(
                    [sys.executable, __file__, device, norm, str(seed)], check=True
                )
        from target_report import report

        report(device)
