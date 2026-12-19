import sys
import json, time, torch
from pathlib import Path
from model import Model


@torch.inference_mode()
def measure(m, x, n=8, reps=10):
    def now():
        if x.is_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def call(k):
        return m(x) if m.c["vision"] else m.generate(x, k)

    for _ in range(3):
        call(n)
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for _ in range(reps):
        t = now()
        call(1)
        first = now() - t
        t = now()
        call(n)
        total = now() - t
        rows.append(
            dict(
                first_ms=first * 1000,
                total_ms=total * 1000,
                rate=len(x) * (1 if m.c["vision"] else n) / total,
            )
        )
    return dict(
        batch=len(x),
        length=x.shape[1] if not m.c["vision"] else 64,
        samples=rows,
        peak=torch.cuda.max_memory_allocated() if x.is_cuda else None,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for p in sorted(
        Path("runs").glob((sys.argv[1] if len(sys.argv) > 1 else "*") + "/last.pt")
    ):
        s = torch.load(p, map_location="cpu", weights_only=True)
        c = s["config"]
        d = c["device"]
        m = Model(c).to(d).eval()
        m.load_state_dict(s["model"])
        torch.manual_seed(0)
        with torch.autocast(
            d,
            dtype=torch.bfloat16 if c["precision"] == "bf16" else torch.float16,
            enabled=c["precision"] != "fp32",
        ):
            out = [
                measure(
                    m,
                    torch.randn(b, 3, 32, 32, device=d)
                    if c["vision"]
                    else torch.randint(256, (b, l), device=d),
                )
                for b in [1, 4]
                for l in ([64] if c["vision"] else [8, c["length"] - 8])
            ]
        p.with_name("bench.json").write_text(json.dumps(out))
