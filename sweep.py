import json, sys
from train import run

base = json.load(open("pilot.json"))
variants = [dict(norm=n) for n in ["ln", "rms", "dyt", "adaptive"]]
if sys.argv[1] == "pilot":
    for s in [1, 2, 3]:
        for v in variants:
            run(dict(base, seed=s, **v), f"runs/{v['norm']}-{s}")
elif sys.argv[1] == "vision":
    for n in (10, 100):
        for v in variants[:3]:
            run(
                dict(base, vision=n, dataset=f"cifar{n}", position="learned", **v),
                f"runs/cifar{n}-{v['norm']}",
            )
elif sys.argv[1] == "ablate":
    for k, values in dict(
        alpha=[0.1, 1.0, 2.0],
        norm=["fixed", "identity"],
        shared=[True],
        gain=[False],
        bias=[False],
        depth=[4],
        d=[64],
        lr=[0.001, 0.01],
        length=[32, 128],
        precision=["bf16", "fp16"],
        pre=[False],
    ).items():
        for v in values:
            c = {**base, k: v}
            c["batch"] = 512 // c["length"]
            run(c, f"runs/ab-{k}-{v}")

else:
    raise SystemExit("Choose pilot, vision or ablate")
