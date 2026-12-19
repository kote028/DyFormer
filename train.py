import os, json, time, math, sys
from pathlib import Path
import torch
from torch.nn import functional as F
import torch.distributed as dist
from model import Model, Tanh
from corpus import load, batch


def run(c, path, resume=False, stop=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    world = int(os.getenv("WORLD_SIZE", 1))
    rank = int(os.getenv("RANK", 0))
    dev = c["device"]
    gpu = dev == "cuda"
    if gpu:
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0)))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if gpu else "gloo")
    torch.manual_seed(c["seed"])
    torch.use_deterministic_algorithms(True)
    train, val, test = load(c)
    raw = Model(c).to(dev)
    model = (
        torch.nn.parallel.DistributedDataParallel(
            raw, device_ids=[torch.cuda.current_device()] if gpu else None
        )
        if world > 1
        else raw
    )
    opt = torch.optim.AdamW(raw.parameters(), lr=c["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=c.get("scale", 1024.0),
        enabled=c["precision"] == "fp16" and gpu,
    )
    dtype = dict(fp32=torch.float32, bf16=torch.bfloat16, fp16=torch.float16)[
        c["precision"]
    ]
    history = []
    if resume:
        state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        assert state["config"] == c and state["world"] == world
        raw.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scale"])
        history = state["history"]
    B, L, A, N = c["batch"], c["length"], c["accum"], c["steps"]
    vision = c["vision"]

    def sync():
        if gpu:
            torch.cuda.synchronize()

    def forward(net, data, i):
        x, y = [t.to(dev) for t in batch(c, data, i)]
        with torch.autocast(dev, dtype, enabled=dtype != torch.float32):
            z = net(x)
            return F.cross_entropy(z.flatten(0, -2), y.flatten()), z, y

    @torch.no_grad()
    def evaluate(data):
        raw.eval()
        ids = (
            torch.arange(len(data[1]))
            if vision
            else torch.arange(min(64, (len(data) - 1) // L)) * L
        )
        loss = correct = 0
        for i in ids.split(128 if vision else B):
            l, z, y = forward(raw, data, i)
            loss += float(l) * len(i)
            if vision:
                correct += int((z.argmax(-1) == y).sum())
        raw.train()
        return loss / len(ids), correct / len(ids)

    if gpu:
        torch.cuda.reset_peak_memory_stats()
    for j in range(len(history), N):
        lr = (
            c["lr"]
            * min(1, (j + 1) / c["warm"])
            * (
                0.55
                + 0.45
                * math.cos(math.pi * max(0, j + 1 - c["warm"]) / max(1, N - c["warm"]))
            )
        )
        opt.param_groups[0]["lr"] = lr
        gen = torch.Generator().manual_seed(c["seed"] * 10000000 + j)
        ids = torch.randint(
            len(train[1]) if vision else len(train) - L, (world, A, B), generator=gen
        )[rank]
        sync()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total = 0
        for i in ids:
            loss, _, _ = forward(model, train, i)
            total = total + loss.detach() / A
            scaler.scale(loss / A).backward()
        scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(
            raw.parameters(), 1.0, error_if_nonfinite=True
        )
        scaler.step(opt)
        scaler.update()
        sync()
        elapsed = time.perf_counter() - start
        if world > 1:
            dist.all_reduce(total)
        row = dict(
            step=j + 1,
            lr=lr,
            loss=float(total) / world,
            grad=float(grad),
            seconds=elapsed,
            alpha={
                k: float(m.alpha.detach().mean())
                for k, m in raw.named_modules()
                if isinstance(m, Tanh)
            },
        )
        history.append(row)
        if (j + 1) % 20 == 0 or j + 1 in (N, stop):
            row["val"], acc = evaluate(val)
            if vision:
                row["accuracy"] = acc
            if rank == 0:
                torch.save(
                    dict(
                        config=c,
                        world=world,
                        history=history,
                        model=raw.state_dict(),
                        opt=opt.state_dict(),
                        scale=scaler.state_dict(),
                    ),
                    path / "tmp.pt",
                )
                (path / "tmp.pt").replace(path / "last.pt")
            if stop == j + 1:
                return
    if rank:
        return
    test_loss, acc = evaluate(test)
    metrics = dict(
        train=history[-1]["loss"],
        val=history[-1]["val"],
        test=test_loss,
        peak_grad=max(r["grad"] for r in history),
        rate=N
        * B
        * A
        * world
        * (1 if vision else L)
        / sum(r["seconds"] for r in history),
        params=sum(p.numel() for p in raw.parameters() if p.requires_grad),
        peak_bytes=torch.cuda.max_memory_allocated() if gpu else None,
    )
    metrics.update(dict(accuracy=acc) if vision else dict(ppl=math.exp(test_loss)))
    raw.eval()
    layers = {}

    def probe(name):
        def hook(m, args, out):
            x = args[0].float()
            y = out[0].float()
            rms = y.square().mean((0, 1)).sqrt()
            layers[name] = dict(
                entropy=m.entropy,
                residual=float(y.square().mean().sqrt()),
                hist=torch.histc(x, 32, -8, 8).tolist(),
                silent=int((rms < 1e-6).sum()),
                unstable=int(((rms > 100) | ~rms.isfinite()).sum()),
            )

        return hook

    def sat(name):
        def hook(m, args, out):
            layers[name] = dict(
                saturation=float(
                    ((m.alpha * args[0]).tanh().abs() > 0.99).float().mean()
                )
            )

        return hook

    for i, b in enumerate(raw.blocks):
        b.inspect = True
        b.register_forward_hook(probe(str(i)))
    for name, m in raw.named_modules():
        if isinstance(m, Tanh):
            m.register_forward_hook(sat(name))
    with torch.no_grad():
        forward(raw, val, torch.arange(B) * (1 if vision else L))
    result = dict(
        config=c, history=history, metrics=metrics, layers=layers, world=world
    )
    (path / "result.json").write_text(json.dumps(result, allow_nan=False))
    print(path, metrics, flush=True)
    return result


if __name__ == "__main__":
    run(json.load(open(sys.argv[1])), sys.argv[2], "--resume" in sys.argv)
