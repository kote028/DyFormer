from corpus import load
from hashlib import sha256
import torch


def audit():
    torch.set_num_threads(1)
    for n in (10, 100):
        data = load(dict(vision=n))
        hashes = [{sha256(t.numpy().tobytes()).digest() for t in x} for x, _ in data]
        assert sum(map(len, hashes)) == len(set.union(*hashes))
        print(n, [len(x) for x, _ in data], "zero cross-split exact duplicates")


if __name__ == "__main__":
    audit()
