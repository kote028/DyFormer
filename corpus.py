import hashlib
from pathlib import Path
import torch


def prepare(name, limit=50000):
    if name == "wiki2":

        def read(s):
            path = "data/" + s + ".parquet"
            try:
                import pyarrow.parquet as pq

                return pq.read_table(path)["text"].to_pylist()
            except ImportError:
                import duckdb

                return [row[0] for row in duckdb.read_parquet(path).fetchall()]

        splits = [read(s) for s in ("test", "validation", "train")]
    else:
        from datasets import load_dataset

        ds = load_dataset(
            *{
                "wiki103": ("Salesforce/wikitext", "wikitext-103-raw-v1"),
                "stories": ("roneneldan/TinyStories",),
                "open": ("Skylion007/openwebtext",),
            }[name],
            streaming=True,
        )

        def rows(s):
            return [r["text"] for r in ds[s].take(limit)]

        if name == "wiki103":
            splits = [rows(s) for s in ("test", "validation", "train")]
        elif name == "stories":
            v = rows("validation")
            splits = [v[::2], v[1::2], rows("train")]
        else:
            v = rows("train")
            splits = [v[: limit // 10], v[limit // 10 : limit // 5], v[limit // 5 :]]
    Path("data").mkdir(exist_ok=True)
    seen = set()
    for s, rows in zip(["test", "val", "train"], splits):
        with open(f"data/{name}.{s}", "wb") as f:
            for r in rows:
                b = r.strip().encode()
                h = hashlib.sha256(b).digest()
                if b and h not in seen:
                    f.write(b + b"\n")
                    seen.add(h)


def load(c):
    if c["vision"]:
        import torchvision.datasets as tv

        cls = getattr(tv, "CIFAR" + str(c["vision"]))
        a, b = [cls("data", train=t, download=False) for t in (True, False)]
        idx = torch.randperm(len(a), generator=torch.Generator().manual_seed(42))

        def pair(ds, i):
            return torch.from_numpy(ds.data)[i].permute(0, 3, 1, 2), torch.tensor(
                ds.targets
            )[i]

        def digest(image):
            return hashlib.sha256(image.tobytes()).digest()

        test_hashes = {digest(t) for t in b.data}
        hashes = [digest(t) for t in a.data]
        val = [i for i in idx[-5000:].tolist() if hashes[i] not in test_hashes]
        heldout = test_hashes.union(hashes[i] for i in val)
        train = [i for i in idx[:-5000].tolist() if hashes[i] not in heldout]
        return (
            pair(a, torch.tensor(train)),
            pair(a, torch.tensor(val)),
            pair(b, slice(None)),
        )
    return [
        torch.from_file(str(p), size=p.stat().st_size, dtype=torch.uint8)
        for p in [
            Path("data/" + c["dataset"] + "." + s) for s in ["train", "val", "test"]
        ]
    ]


def batch(c, data, i):
    if c["vision"]:
        return data[0][i].float() / 127.5 - 1, data[1][i]
    t = data[i[:, None] + torch.arange(c["length"] + 1)].long()
    return t[:, :-1], t[:, 1:]


if __name__ == "__main__":
    import sys

    prepare(sys.argv[1])
