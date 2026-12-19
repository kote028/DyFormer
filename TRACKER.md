# Phase gates

Status describes local evidence. A pilot passes when the measurement is valid even if the hypothesis fails.

Phase | Acceptance criterion | Evidence and remaining work
---|---|---
1 Analysis | Record sources, hypotheses and deviations before training | Passed, METHODOLOGY.md
2 Decoder | Match cached and full causal logits with both position schemes, run MHA and GQA | Passed, test_core.py
3 Transforms | All alternatives execute, scalar and affine gradients pass finite differences, finite precision probes | Passed on CPU
4 Data | Hash inputs and rule out exact record overlap | WikiText-2 passed, optional Hugging Face streams unverified
5 Training | Replay interrupted run and exercise distributed updates | Passed CPU resume and two-process Gloo smoke test, CUDA pending
6 Control | Pair three seeds and reproduce end metrics | Passed at pilot scale, 12 runs
7 Ablations | Record all one-factor runs with matched training budget | Passed 17 single-seed variants, including CPU BF16 and FP16
8 Mechanisms | Inspect residual, saturation, gradient, entropy and channel statistics | Passed on validation probes, causal explanation open
9 Inference | Record timing distributions for two batch sizes and two text lengths | Passed CPU, GPU memory and timing pending
10 Triton | Compare forward and backward to PyTorch and profile on hardware | Open, CPU fallback tested only
11 Vision | Train six models and record held-out accuracy and throughput | Passed, six single-seed CPU runs on audited splits in VISION.md
12 Adaptive | Compare paired channel scales including cost and generalization | Passed pilot, no observed mean improvement
13 Dashboard | Build TS and serve real curves and generation | Build and Python handlers tested, browser verification pending
14 Reproduction | Clean rerun, automated tests, Docker and CI | 21 local tests passed, all 29 text runs repeated exactly for final losses, peak gradients and perplexity. Docker and hosted CI unverified
15 Reporting | Supply raw records, checkpoints, statistics and sources | Local artifacts supplied, LaTeX compilation unverified
