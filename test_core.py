import json, torch, pytest
from model import Model, Tanh
from train import run
from corpus import batch

c = json.load(open("pilot.json"))
torch.set_num_threads(1)


@pytest.mark.parametrize("norm", ["ln", "rms", "identity", "fixed", "adaptive", "dyt"])
@pytest.mark.parametrize("position", ["learned", "rope"])
def test_cache(norm, position):
    m = Model(dict(c, norm=norm, position=position))
    x = torch.randint(256, (2, 9))
    y = m(x)
    a, p = m(x[:, :4], [])
    b, _ = m(x[:, 4:], p)
    torch.testing.assert_close(y, torch.cat([a, b], 1))
    assert m.generate(x, 3).shape == (2, 12)


def test_gradient():
    m = Tanh(4).double()
    x = torch.randn(2, 4, dtype=torch.double, requires_grad=True)

    def f(x, *args):
        return torch.func.functional_call(
            m, dict(zip(dict(m.named_parameters()), args)), x
        )

    assert torch.autograd.gradcheck(f, (x, *m.parameters()))
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        z = torch.tensor([1e4, -1e4, 0, 1], dtype=dtype, requires_grad=True)
        Tanh(4).to(dtype)(z).sum().backward()
        assert torch.isfinite(z.grad).all()


def test_recover(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "data"
    p.mkdir()
    for i, s in enumerate(["train", "val", "test"]):
        (p / ("wiki2." + s)).write_bytes(bytes([i, 3, 4]) * 2000)
    conf = dict(c, steps=3, checkpoint=True)
    run(conf, "a", stop=2)
    a = run(conf, "a", True)
    b = run(conf, "b")
    assert a["metrics"]["test"] == b["metrics"]["test"]
    x, y = batch(c, torch.arange(100), torch.tensor([1]))
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_vision():
    m = Model(dict(c, vision=10, position="learned"))
    assert m(torch.rand(3, 3, 32, 32)).shape == (3, 10)


def test_bench():
    from bench import measure

    r = measure(Model(c), torch.zeros(1, 4, dtype=torch.long), reps=2)
    assert len(r["samples"]) == 2 and all(t["rate"] > 0 for t in r["samples"])


def test_split_priority(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from corpus import prepare

    monkeypatch.chdir(tmp_path)
    p = tmp_path / "data"
    p.mkdir()
    for s in ["train", "validation", "test"]:
        pq.write_table(
            pa.table({"text": [s, " match ", "match", ""]}), p / (s + ".parquet")
        )
    prepare("wiki2")
    assert (p / "wiki2.train").read_bytes() == b"train\n"
    assert (p / "wiki2.val").read_bytes() == b"validation\n"
    assert (p / "wiki2.test").read_bytes() == b"test\nmatch\n"


def test_kernel_fallback():
    from kernels import eager, fused

    args = [torch.randn(n, requires_grad=True) for n in [(2, 4), (1,), (4,), (4,)]]
    torch.testing.assert_close(fused(*args), eager(*args))


def test_paired():
    def weights(norm):
        torch.manual_seed(11)
        m = Model(dict(c, norm=norm, kv=4, activation="gelu"))
        assert m(torch.zeros(1, 5, dtype=torch.long)).isfinite().all()
        return [v for v in m.parameters() if v.ndim == 2]

    for norm in ["ln", "rms", "adaptive"]:
        torch.testing.assert_close(weights("dyt"), weights(norm))


@pytest.mark.parametrize("precision", [torch.bfloat16, torch.float16])
def test_entropy(precision):
    m = Model(c).eval()
    for b in m.blocks:
        b.inspect = True
    with torch.autocast("cpu", precision), torch.no_grad():
        m(torch.randint(256, (4, 64)))
    for b in m.blocks:
        assert 0 <= b.entropy < 5
