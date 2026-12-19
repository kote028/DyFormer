# Controlled normalization comparison

12th Gen Intel(R) Core(TM) i7-1255U · Torch 2.6.0+cpu · cpu FP32. WikiText-2 raw UTF-8, seeds 1–3, width 32, two blocks, batch 8 × 64 bytes, 100 AdamW updates, 51,200 targets per seed. Matched data indices and schedule. Each row reports mean ± sample SD.

Model | Final training loss | Test byte perplexity | Latency ms | Peak process RSS MiB | Peak GPU allocated MiB
---|---|---|---|---|---
LayerNorm | 2.6928 ± 0.0795 | 15.4566 ± 0.2950 | 2.4435 ± 0.3878 | 341.6263 ± 1.0137 | Unavailable
RMSNorm | 2.7151 ± 0.0811 | 15.7675 ± 0.3449 | 3.3134 ± 0.9644 | 341.6328 ± 0.6037 | Unavailable
DyT | 2.9112 ± 0.0660 | 19.8225 ± 1.1741 | 2.9793 ± 1.0664 | 342.8242 ± 0.2473 | Unavailable

Loss is in nats per byte. Test uses 4,096 targets. Latency includes prefill of eight bytes and eight greedy output bytes, batch one, three warmups and ten trials per seed summarized by median. Each run starts a new process. RSS covers startup through evaluation. GPU figures require CUDA and refer to PyTorch allocations through evaluation.

## Paired scale ablation

Validation loss at each checkpoint. Both start at α = 0.5 with trainable gain and bias. Only α trainability changes. Negative differences favor learning.

Step | Learned | Frozen | Learned minus frozen
---|---|---|---
20 | 4.3828 ± 0.0550 | 4.4375 ± 0.0473 | -0.0547 ± 0.0091
40 | 3.0604 ± 0.0454 | 3.0727 ± 0.0444 | -0.0123 ± 0.0026
60 | 2.9434 ± 0.0538 | 2.9583 ± 0.0578 | -0.0149 ± 0.0058
80 | 2.8973 ± 0.0472 | 2.9103 ± 0.0514 | -0.0129 ± 0.0043
100 | 2.8828 ± 0.0493 | 2.8946 ± 0.0512 | -0.0118 ± 0.0019
