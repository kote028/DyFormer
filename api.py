from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import torch, json
from model import Model
from pathlib import Path

torch.set_num_threads(1)
app = FastAPI()


def paths():
    return {p.parent.name: p for p in Path("runs").glob("*/result.json")}


@app.get("/results")
def results():
    out = {}
    for name, p in paths().items():
        b = p.with_name("bench.json")
        probe = p.with_name("probe.json")
        out[name] = dict(
            json.loads(p.read_text()),
            probe=json.loads(probe.read_text()) if probe.exists() else {},
            bench=json.loads(b.read_text()) if b.exists() else [],
        )
    return out


@app.get("/generate")
def generate(run: str, prompt: str, n: int = 16):
    if run not in paths():
        raise HTTPException(404)
    s = torch.load(
        paths()[run].with_name("last.pt"), map_location="cpu", weights_only=True
    )
    c = s["config"]
    if c["vision"] or not prompt or n < 1 or len(prompt.encode()) + n > c["length"]:
        raise HTTPException(400, "Choose text model and shorter input")
    m = Model(c).eval()
    m.load_state_dict(s["model"])
    return bytes(
        m.generate(torch.tensor([list(prompt.encode())]), n)[0].tolist()
    ).decode(errors="replace")


@app.get("/")
def index():
    return FileResponse("index.html")


@app.get("/app.js")
def script():
    return FileResponse("app.js")
