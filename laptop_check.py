"""Replay one CPU pilot in a temporary directory and report Linux process peak RSS."""
import json
import resource
import sys
import tempfile
from pathlib import Path
from train import run

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "dyt-1"
    saved = json.loads((Path("runs") / name / "result.json").read_text())
    config = saved["config"]
    if config["device"] != "cpu" or saved["world"] != 1:
        raise ValueError("Choose a single-process CPU run")
    with tempfile.TemporaryDirectory() as tmp:
        replay = run(config, tmp)
    for key in ("train", "val", "test", "peak_grad"):
        assert replay["metrics"][key] == saved["metrics"][key], key
    print(f"{name} matched. Peak process RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB")
