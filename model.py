import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class Tanh(nn.Module):
    def __init__(self, d, norm="dyt", alpha=0.5, gain=True, bias=True, **kw):
        super().__init__()
        self.alpha = nn.Parameter(
            torch.full((d if norm == "adaptive" else 1,), float(alpha)),
            requires_grad=norm != "fixed",
        )
        self.gamma = nn.Parameter(torch.ones(d), requires_grad=gain)
        self.beta = nn.Parameter(torch.zeros(d), requires_grad=bias)

    def forward(self, x):
        return self.gamma * torch.tanh(self.alpha * x) + self.beta


class RMS(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        y = x.float() if x.element_size() < 4 else x
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)).to(
            x
        ) * self.weight


def rotate(x, pos):
    a, b = x.chunk(2, -1)
    angle = pos[:, None].float() * 10000 ** (
        -torch.arange(a.size(-1), device=x.device) / a.size(-1)
    )
    c, s = angle.cos().to(x), angle.sin().to(x)
    return torch.cat([a * c - b * s, b * c + a * s], -1)


class Block(nn.Module):
    def __init__(self, c, norm):
        super().__init__()
        d = c["d"]
        self.h, self.k = c["heads"], c["kv"]
        assert self.h % self.k == 0 and d % (2 * self.h) == 0
        self.w = d // self.h
        self.qkv = nn.Linear(d, d + 2 * self.k * self.w, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gated = c["activation"] == "swiglu"
        self.up = nn.Linear(d, (8 if self.gated else 4) * d)
        self.down = nn.Linear(4 * d, d)
        self.a, self.b = norm(), norm()
        self.pre = c["pre"]
        self.rope = c["position"] == "rope"
        self.causal = c["vision"] == 0
        self.inspect = False

    def forward(self, x, past=None):
        B, T, D = x.shape
        z = self.a(x) if self.pre else x
        q, k, v = [
            t.transpose(1, 2)
            for t in self.qkv(z)
            .view(B, T, -1, self.w)
            .split([self.h, self.k, self.k], 2)
        ]
        offset = 0 if past is None else past[0].size(2)
        pos = torch.arange(offset, offset + T, device=x.device)
        if self.rope:
            q, k = rotate(q, pos), rotate(k, pos)
        if past is not None:
            k, v = [torch.cat([p, t], 2) for p, t in zip(past, (k, v))]
        cache = k, v
        k, v = [t.repeat_interleave(self.h // self.k, 1) for t in cache]
        mask = (
            pos[:, None] >= torch.arange(offset + T, device=x.device)
            if self.causal
            else None
        )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        if self.inspect:
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.w)
            if mask is not None:
                scores.masked_fill_(~mask, -torch.inf)
            p = scores.float().softmax(-1)
            self.entropy = float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean())
        x = x + self.out(y.transpose(1, 2).reshape(B, T, D))
        if not self.pre:
            x = self.a(x)
        z = self.up(self.b(x) if self.pre else x)
        if self.gated:
            u, g = z.chunk(2, -1)
            z = u * F.silu(g)
        else:
            z = F.gelu(z)
        x = x + self.down(z)
        return (x if self.pre else self.b(x)), cache


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["d"]
        if c["position"] not in ("learned", "rope") or c["activation"] not in (
            "swiglu",
            "gelu",
        ):
            raise ValueError("Unknown position or activation")
        if c.get("shared") and c["norm"] not in ("adaptive", "dyt"):
            raise ValueError("Sharing requires learned alpha")
        self.c = c

        def norm():
            n = c["norm"]
            if n in ("fixed", "adaptive", "dyt"):
                return Tanh(**c)
            return {
                "ln": lambda: nn.LayerNorm(d),
                "rms": lambda: RMS(d),
                "identity": nn.Identity,
            }[n]()

        self.embed = nn.Conv2d(3, d, 4, 4) if c["vision"] else nn.Embedding(256, d)
        self.pos = nn.Embedding(c["length"], d) if c["position"] == "learned" else None
        self.blocks = nn.ModuleList(Block(c, norm) for _ in range(c["depth"]))
        self.final = norm()
        self.head = nn.Linear(d, c["vision"] or 256, bias=False)
        if c.get("shared"):
            for m in self.modules():
                if isinstance(m, Tanh):
                    m.alpha = self.final.alpha

    def forward(self, t, cache=None):
        x = self.embed(t)
        if self.c["vision"]:
            x = x.flatten(2).transpose(1, 2)
        start = cache[0][0].size(2) if cache else 0
        assert start + x.size(1) <= self.c["length"]
        if self.pos is not None:
            x = x + self.pos(torch.arange(start, start + x.size(1), device=x.device))
        states = []
        for i, b in enumerate(self.blocks):
            if self.training and self.c.get("checkpoint"):
                x, _ = checkpoint(b, x, use_reentrant=False)
            else:
                x, state = b(x, cache[i] if cache else None)
                states.append(state)
        x = self.final(x)
        logits = self.head(x.mean(1) if self.c["vision"] else x)
        return logits if cache is None else (logits, states)

    @torch.no_grad()
    def generate(self, t, n):
        cache = []
        for _ in range(n):
            logits, cache = self(t if not cache else t[:, -1:], cache)
            t = torch.cat([t, logits[:, -1].argmax(-1, keepdim=True)], 1)
        return t
