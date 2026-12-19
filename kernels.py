import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton:

    @triton.jit
    def _kernel(
        X,
        A,
        G,
        B,
        Y,
        DY,
        DA,
        DG,
        DB,
        N: tl.constexpr,
        D: tl.constexpr,
        BACK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        j = i % D
        x = tl.load(X + i, m, 0.0).to(tl.float32)
        a = tl.load(A)
        g = tl.load(G + j, m, 0.0)
        t = 2.0 * tl.sigmoid(2.0 * a * x) - 1.0
        if BACK:
            dy = tl.load(DY + i, m, 0.0).to(tl.float32)
            dz = dy * g * (1.0 - t * t)
            tl.store(Y + i, dz * a, m)
            tl.atomic_add(DA, tl.sum(dz * x, 0))
            tl.atomic_add(DG + j, dy * t, m)
            tl.atomic_add(DB + j, dy, m)
        else:
            tl.store(Y + i, g * t + tl.load(B + j, m, 0.0), m)

    class Fused(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, a, g, b):
            ctx.save_for_backward(x, a, g, b)
            y = torch.empty_like(x)
            _kernel[(triton.cdiv(x.numel(), 256),)](
                x, a, g, b, y, y, a, g, b, x.numel(), x.size(-1), False, 256
            )
            return y

        @staticmethod
        def backward(ctx, dy):
            x, a, g, b = ctx.saved_tensors
            dx = torch.empty_like(x)
            da, dg, db = map(torch.zeros_like, (a, g, b))
            _kernel[(triton.cdiv(x.numel(), 256),)](
                x,
                a,
                g,
                b,
                dx,
                dy.contiguous(),
                da,
                dg,
                db,
                x.numel(),
                x.size(-1),
                True,
                256,
            )
            return dx, da, dg, db


def eager(x, a, g, b):
    return g * torch.tanh(a * x) + b


def fused(x, a, g, b):
    if (
        triton
        and x.is_cuda
        and a.numel() == 1
        and all(t.dtype == torch.float32 and t.is_contiguous() for t in (x, a, g, b))
    ):
        return Fused.apply(x, a, g, b)
    return eager(x, a, g, b)


if __name__ == "__main__":
    import json

    if not triton or not torch.cuda.is_available():
        raise SystemExit("Requires CUDA and Triton")
    x, a, g, b = [
        torch.randn(*shape, device="cuda", requires_grad=True)
        for shape in [(2048, 512), (1,), (512,), (512,)]
    ]
    dy = torch.randn_like(x)

    def check(fn):
        y = fn(x, a, g, b)
        return y, *torch.autograd.grad(y, (x, a, g, b), dy)

    for u, v in zip(check(eager), check(fused)):
        torch.testing.assert_close(u, v, rtol=0.001, atol=0.005)
    for name, fn in [
        ("eager", eager),
        ("compiled", torch.compile(eager)),
        ("triton", fused),
        ("ln", lambda x, a, g, b: torch.nn.functional.layer_norm(x, (512,), g, b)),
        ("rms", lambda x, a, g, b: torch.nn.functional.rms_norm(x, (512,), g, 1e-5)),
    ]:
        for backward in [False, True]:

            def call():
                y = fn(x, a, g, b)
                if backward:
                    torch.autograd.grad(y, (x, a, g, b), dy, allow_unused=True)

            ms = triton.testing.do_bench(call, warmup=50, rep=200, return_mode="median")
            print(
                json.dumps(
                    dict(
                        name=name,
                        backward=backward,
                        ms=ms,
                        minimum_GBs=x.numel() * 4 * (4 if backward else 2) / ms / 1e6,
                    )
                )
            )
