from pathlib import Path
import json, statistics


def report():
    lines = [
        "# Vision pilot",
        "",
        "One seed per model. Training rate and batch-four inference rate in images/s. Validation columns give top-1 fractions after 20 and 100 steps. Test covers all 10,000 images.",
        "",
        "Run | Val 20 | Val 100 | Test accuracy | Peak norm | Train/s | Infer/s",
        "---|---|---|---|---|---|---",
    ]
    for n in (10, 100):
        for norm in ("ln", "rms", "dyt"):
            p = Path(f"runs/cifar{n}-{norm}")
            r = json.loads((p / "result.json").read_text())
            m = r["metrics"]
            b = json.loads((p / "bench.json").read_text())
            assert b[1]["batch"] == 4 and len(r["history"]) == 100
            values = [r["history"][i]["accuracy"] for i in [19, 99]] + [
                m["accuracy"],
                m["peak_grad"],
                m["rate"],
                statistics.median(v["rate"] for v in b[1]["samples"]),
            ]
            lines.append(p.name + " | " + " | ".join(f"{v:.4f}" for v in values))
    Path("VISION.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
