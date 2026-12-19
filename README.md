# DyFormer

DyFormer is a PyTorch research framework for comparing LayerNorm, RMSNorm and Dynamic Tanh (DyT) under matched training conditions. It implements the method from [Transformers without Normalization](https://arxiv.org/abs/2503.10622) by Zhu et al. and tests it in a small CPU pilot.

## WikiText-2 results

Each decoder trained for 100 updates on 51,200 byte targets per seed. The table shows means across three paired seeds, with sample standard deviations for test perplexity. Lower values are better.

| Model | Final training loss | Validation loss | Test perplexity per byte |
|---|---:|---:|---:|
| LayerNorm | 2.693 | 2.674 | 15.46 ± 0.30 |
| RMSNorm | 2.715 | 2.693 | 15.77 ± 0.34 |
| DyT | 2.911 | 2.883 | 19.82 ± 1.17 |

**Learning the DyT scale helped most early in training.** Compared with freezing α at 0.5, learning it reduced mean validation loss by 0.0547 nats per byte at step 20 and 0.0118 at step 100. DyT still trailed both baselines. These results apply to this small decoder and training budget. The paper used a different language-model recipe.

Explore the [model](model.py), [configuration](pilot.json), [paired measurements](targets/cpu), [experiment logs](runs), [research report](report.tex) and [checkpoint license](WEIGHTS-LICENSE.txt). The public checkout includes language checkpoints and metrics for both tracks. Vision checkpoints can be regenerated locally.

## Laptop defaults

The Intel Core i7-1255U host has Intel Iris Xe integrated graphics sharing system memory. The installed PyTorch CPU build reports neither CUDA nor XPU. Keep the primary runs on CPU with FP32, one intra-op thread and one model at a time. The dashboard also uses one PyTorch thread. GPU experiments are optional external work.

With the environment active, run `python laptop_check.py` or `python laptop_check.py cifar100-dyt` to replay a saved pilot using the local dataset cache without overwriting results. Linux peak process RSS measured 343.8 MiB and 680.0 MiB respectively in separate processes. These figures exclude other applications and dataset preparation. For larger models reduce batch and increase accum proportionally to preserve targets per update.

## Reproduce the CPU study

Use a fresh checkout to preserve the supplied timings. Commands below run from the repository root on Linux with Python 3.11, curl and sha256sum.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
bash launch.sh
```

The script checks raw and processed hashes, runs tests, trains 12 paired models and 17 one-factor variants, measures inference and generates the results tables. It overwrites matching run names. Use environment.txt for the exact observed package inventory. The source archive excludes data. The validated host was an Intel i7-1255U, 16 GB installed RAM (about 15 GiB reported by Linux), Python 3.11.16, PyTorch 2.6.0+cpu, one intra-op thread. Timings vary with system load.

```bash
docker build -t dyformer .
docker run --rm dyformer
docker run --rm -v "$PWD/runs:/work/runs" dyformer bash launch.sh
pdflatex report.tex
```

## Architecture

```mermaid
flowchart LR
 A[UTF-8 records] --> B[Disjoint byte caches]
 B --> C[Token embedding]
 D[CIFAR] --> E[4x4 patch projection]
 C --> F[Transformer blocks]
 E --> F
 F --> G[Final transform]
 G --> H[Causal vocabulary head]
 G --> I[Mean pool and class head]
 H --> J[AdamW and checkpoint]
 I --> J
 J --> K[Benchmark and probes]
 K --> L[FastAPI and Plotly]
```

```mermaid
flowchart LR
 X[Residual] --> N[Chosen transform] --> A[QKV and attention] --> S[Add]
 X --> S
 S --> M[Chosen transform] --> P[SwiGLU or GELU] --> T[Add]
 S --> T
```

The diagram shows preactivation. Setting pre to false moves each block transform after its residual addition while retaining the final transform. Attention uses PyTorch SDPA, explicit offset-aware masks and unexpanded KV caches. GQA repeats keys and values for computation. The implementation favors inspectability over memory efficiency.

## Configure and restore

Copy pilot.json and edit norm (ln, rms, dyt, fixed, identity, adaptive), d, depth, heads, kv, position (rope or learned), activation (swiglu or gelu), alpha, gain, bias, shared, pre, length, accum, checkpoint, device and precision. Set kv equal to heads for MHA. Head width must be even. Fixed freezes α. Disabling gain or bias freezes it at the neutral value. Adaptive uses one learned scale per channel. See sweep.py for all exact changes.

```bash
python train.py pilot.json runs/custom
python train.py pilot.json runs/custom --resume
torchrun --standalone --nproc-per-node 2 train.py pilot.json runs/ddp
python bench.py custom
python diagnose.py
```

Resume requires identical config, cache and world size. Updates use independent per-step deterministic index generators with no dropout. Checkpoints replace last.pt every 20 steps and at completion. Global targets per step equal batch × length × accum × world size. DDP synchronizes each microbatch. For GPU use a matching CUDA build, device cuda and CUBLAS_WORKSPACE_CONFIG=:4096:8. FP16 uses CUDA loss scaling and fails on nonfinite gradients. Run python kernels.py with CUDA and Triton 3.2.0 to compare the separate experimental kernel against eager, compiled and normalized operators. The bandwidth number estimates minimum tensor traffic divided by time. No hardware counter measurement is available.

## Data and vision

WikiText-2 preprocessing deduplicates stripped nonempty lines with test then validation priority, joins by newline and maps raw UTF-8 bytes to IDs 0–255. The tokenizer is stateless. Sampling is with replacement. Validation and test use the first 64 nonoverlapping target windows per split. Length ablations change evaluation coverage and batch size. Do not interpret them as isolating context alone.

Optional stream adapters require datasets==3.6.0. Run python corpus.py stories, wiki103 or open and set dataset to that key. These use at most 50,000 records per source split, split TinyStories validation by parity and partition OpenWebText by ordered 10/10/80 percent slices. Archive the caches and hashes before comparing runs because remote revisions can change. Exact record checks cannot detect semantic overlap.

```bash
python vision_data.py
python audit_vision.py
python sweep.py vision
python bench.py 'cifar*'
python diagnose.py
python vision_report.py
```

Vision uses 64 learned patch positions and bidirectional attention. RGB values map to [−1,1]. A fixed permutation with seed 42 reserves 5,000 candidate training images for validation. We exclude exact image matches across splits with test then validation priority. This leaves 44,988 training and 4,999 validation records for CIFAR-100, and 45,000 and 5,000 for CIFAR-10. Each model sees 800 sampled images over 100 updates with no augmentation. This deliberately short pilot measures early optimization. The official test set remains separate.

## Inspect real runs

```bash
npm ci && npm run build
uvicorn api:app --host 127.0.0.1
```

Open http://127.0.0.1:8000. The checked-in app.js also works without rebuilding. React and Plotly load from CDNs. Use trusted local checkpoints. The generation endpoint returns greedy UTF-8 with replacement for invalid byte sequences. Keep prompt plus continuation within the model context.

Each fully reproduced runs subdirectory contains result.json (per-update loss, preclip global gradient, mean scales by site, evaluation and configuration), last.pt, bench.json (three warmups and ten timed samples per shape) and probe.json (FP32 validation gradients and feed-forward channel RMS). Timing starts after input construction in inference. TTFT uses a separate one-token call. Eight-byte throughput includes prefill. Vision timings cover one forward pass. Training rates exclude evaluation and checkpoint writes. Missing GPU readings stay null.

Histograms use 32 bins over [−8,8] with tails omitted. Attention entropy averages query/head entropies in nats. Residual RMS and saturation use one validation batch. Silent and unstable flags use RMS below 1e−6 or above 100 or nonfinite. A single batch cannot prove a neuron permanently inactive. Run `python summarize.py` to generate descriptive statistics locally. The raw records support further paired analyses.

A single command, bash reproduce_vision.sh, runs the vision steps above. After running both tracks, python validate_artifacts.py checks all 35 checkpoint bundles against their logged histories and exercises the dashboard generation handler.

## Three-model target benchmark

See the [raw comparison and scale ablation measurements](targets/cpu). After the CPU pilot, run `python targets.py` to replay the three main variants and a frozen-scale control over seeds 1–3. The benchmark rotates the order of the primary models, uses a fresh process for each run and records process peak RSS. Each JSON includes the full history and inference samples. To regenerate just the table run `python target_report.py`. Latencies are from this separate measurement pass and may differ from the initial pilot timings.

On a separate CUDA-capable Linux host with a compatible PyTorch build, `CUBLAS_WORKSPACE_CONFIG=:4096:8 python targets.py cuda` writes independent results under targets/cuda. GPU allocation statistics are unavailable in the CPU report. The Intel Iris Xe does not serve as a CUDA device.
