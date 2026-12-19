import json, statistics as st
from pathlib import Path
from targets import names, base


def report(device="cpu"):
    folder = Path("targets") / device
    groups = {}
    for n in names:
        rows = []
        for seed in (1, 2, 3):
            r = json.loads((folder / f"{n}-{seed}.json").read_text())
            assert r["config"] == dict(
                base, norm=n, seed=seed, alpha=0.5, device=device
            )
            assert r["world"] == 1 and len(r["history"]) == 100
            assert len(r["benchmark"]["samples"]) == 10
            assert (r["metrics"]["peak_bytes"] is None) == (device == "cpu")
            rows.append(r)
        groups[n] = rows
    assert len({(r["hardware"], r["torch"]) for g in groups.values() for r in g}) == 1
    for i in range(3):
        histories = [g[i]["history"] for g in groups.values()]
        assert all(
            [t["lr"] for t in h] == [t["lr"] for t in histories[0]] for h in histories
        )
        assert all(a == 0.5 for t in histories[-1] for a in t["alpha"].values())
        assert any(a != 0.5 for a in histories[2][-1]["alpha"].values())

    def summary(xs):
        return f"{st.mean(xs):.4f} ± {st.stdev(xs):.4f}"

    lines = [
        "# Controlled normalization comparison",
        "",
        f"{r['hardware']} · Torch {r['torch']} · {device} FP32. WikiText-2 raw UTF-8, seeds 1–3, width 32, two blocks, batch 8 × 64 bytes, 100 AdamW updates, 51,200 targets per seed. Matched data indices and schedule. Each row reports mean ± sample SD.",
        "",
        "Model | Final training loss | Test byte perplexity | Latency ms | Peak process RSS MiB | Peak GPU allocated MiB",
        "---|---|---|---|---|---",
    ]
    for n in list(names)[:3]:
        g = groups[n]
        cells = [summary([v["metrics"][k] for v in g]) for k in ("train", "ppl")]
        cells.append(
            summary(
                [st.median(t["total_ms"] for t in v["benchmark"]["samples"]) for v in g]
            )
        )
        cells.append(summary([v["rss_mib"] for v in g]))
        cells.append(
            "Unavailable"
            if device == "cpu"
            else summary([v["metrics"]["peak_bytes"] / 2**20 for v in g])
        )
        lines.append(" | ".join([names[n], *cells]))
    lines += [
        "",
        "Loss is in nats per byte. Test uses 4,096 targets. Latency includes prefill of eight bytes and eight greedy output bytes, batch one, three warmups and ten trials per seed summarized by median. Each run starts a new process. RSS covers startup through evaluation. GPU figures require CUDA and refer to PyTorch allocations through evaluation.",
        "",
        "## Paired scale ablation",
        "",
        "Validation loss at each checkpoint. Both start at α = 0.5 with trainable gain and bias. Only α trainability changes. Negative differences favor learning.",
        "",
        "Step | Learned | Frozen | Learned minus frozen",
        "---|---|---|---",
    ]
    for step in range(20, 101, 20):
        a, b = [
            [v["history"][step - 1]["val"] for v in groups[n]] for n in ("dyt", "fixed")
        ]
        lines.append(
            " | ".join(
                [
                    str(step),
                    summary(a),
                    summary(b),
                    summary([x - y for x, y in zip(a, b)]),
                ]
            )
        )
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
