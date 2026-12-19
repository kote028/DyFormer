from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.datasets.utils import check_integrity


def fetch(cls):
    root = Path("data")
    root.mkdir(exist_ok=True)
    dest = root / cls.filename
    if not check_integrity(dest, cls.tgz_md5):
        headers = subprocess.check_output(["curl", "-fsSLI", cls.url], text=True)
        size = int(headers.lower().split("content-length:")[-1].split()[0])
        chunk = 4000000

        def get(start):
            end = min(size, start + chunk) - 1
            p = root / f"{cls.filename}.{start}"
            if not p.exists() or p.stat().st_size != end - start + 1:
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--range",
                        f"{start}-{end}",
                        cls.url,
                        "-o",
                        str(p),
                    ],
                    check=True,
                )
            assert p.stat().st_size == end - start + 1
            return p

        with (
            ThreadPoolExecutor(8) as pool,
            dest.with_suffix(".partial").open("wb") as f,
        ):
            for p in pool.map(get, range(0, size, chunk)):
                f.write(p.read_bytes())
        assert check_integrity(f.name, cls.tgz_md5)
        Path(f.name).replace(dest)
    cls(root, download=True)


if __name__ == "__main__":
    for cls in [CIFAR10, CIFAR100]:
        fetch(cls)
