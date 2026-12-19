# How the DyFormer experiment works

## The question

Can a Transformer learn to control large activations without computing statistics across channels? The [paper by Zhu et al.](https://arxiv.org/abs/2503.10622) proposes Dynamic Tanh. This project tests a direct substitution in a small decoder, then isolates the value of learning the scale. The original authors proposed DyT. Our work is the implementation, paired experiments, diagnostics and exploratory channel-wise variant.

## Follow one prediction

1. In [corpus.py](corpus.py), a UTF-8 byte becomes an integer from 0 to 255. For a simple sequence ABC, the model sees A then AB and learns to predict B then C. A 65-byte slice provides 64 targets.
2. In [model.py](model.py), each byte becomes a 32-dimensional vector. Rotary positions encode token order. Four query heads share two key/value heads. The causal mask hides future bytes. Residual connections carry information around attention and the SwiGLU feed-forward network.
3. Two blocks each have a transform before attention and before the feed-forward operation. One final transform precedes the output projection. Switching the five sites together tests the replacement consistently.
4. The output is 256 scores for every position. Cross-entropy penalizes assigning low probability to the actual next byte. During generation, greedy decoding picks the highest-scoring byte and caches keys and values from earlier positions.

## What changes at a transform site?

| Method | Operation on one token |
|---|---|
| LayerNorm | Subtract the channel mean, divide by the stabilized standard deviation, then apply gain and bias. |
| RMSNorm | Divide by the stabilized root mean square and apply gain. The mean is retained. |
| DyT | Apply γ tanh(αx) + β independently to each channel. Each site learns a scalar α and channel-wise γ and β. |

Near zero the slope is approximately γα. At x = 2, changing α from 0.5 to 1 increases the pre-affine output from about 0.76 to 0.96. That also moves the unit closer to saturation, where the local derivative γα(1 − tanh²(αx)) gets small. The affine output and residual stream can still grow.

LayerNorm has 48,000 trainable parameters. DyT adds five scalars, one per site. RMSNorm omits five 32-channel biases, yielding 47,840. The backbone is matched even though those counts differ.

## What makes the comparison fair?

[targets.py](targets.py) changes the transform and pairs seeds 1, 2 and 3 across methods. The batches depend on seed and step. Each model gets the same byte windows, optimizer, schedule, FP32 CPU execution and 100 updates × 8 sequences × 64 targets = 51,200 prediction targets. Sampling uses replacement, so these are not necessarily unique bytes. Seeds vary initialization and data sampling. Pairing makes the comparison less sensitive to one lucky run.

[train.py](train.py) uses AdamW, ten warmup steps, cosine decay and gradient clipping. Final training loss describes the last batch. Validation tracks progress. Test byte perplexity is exp(mean test cross-entropy) on 4,096 held-out targets. For example, exp(2.74) is about 15.5. Lower is better. It is not a percentage, and comparing byte and word perplexity directly is misleading.

## Two different questions, two different answers

**Did DyT match RMSNorm?** No. Mean final validation loss was 2.883 versus 2.693 nats per byte. The gap of 0.190 exceeded the planned tolerance of 0.05. LayerNorm had the lowest mean test perplexity, 15.46, followed by RMSNorm at 15.77 and DyT at 19.82.

**Did learning α help DyT?** Modestly. Starting both versions at 0.5, the control froze only α. Gain and bias still learned. Learned α lowered mean validation loss by 0.0547 at step 20 and 0.0118 at step 100. The early advantage narrowed. This is compatible with DyT losing to both normalization baselines.

The channel-wise extension adds 31 scales per site, 155 extra parameters total. It reached 19.95 mean test perplexity, giving no evidence of an improvement here.

## What might explain the gap?

On a validation probe, roughly 88% of final-site DyT values exceeded 0.99 in absolute value before the affine step. Residual RMS was higher than for RMSNorm. This suggests investigating scale, but does not prove that saturation caused the gap. In one learning-rate ablation, loss improved despite more saturation. A useful follow-up would vary embedding scale independently and rerun paired seeds with a larger budget.

## Engineering checks and limits

- A cache bug could let generation attend to the wrong positions. The tests compare full-sequence logits with chunked cached logits, including a multi-token continuation.
- A low-precision entropy calculation produced nonfinite values when a probability floor rounded to zero. Computing probabilities in FP32 fixed the measurement. Regression tests cover both FP16 and BF16.
- A pixel-level audit detected 13 overlaps in the initial CIFAR-100 split. The corrected run removed 12 training records and one validation record while retaining the official test set. Exact matching cannot rule out near duplicates.
- The [focused benchmark](targets/cpu/REPORT.md) reports medians of ten timed calls after three warmups, then mean and sample SD across seeds. Each call processes eight input bytes and generates eight bytes. Timing variation was substantial. There is no established DyT speed advantage.
- Peak process RSS includes the Python runtime. It cannot stand in for GPU allocation. No GPU or Triton performance claim is supported by this CPU study.
- These models are small and trained briefly. The original language recipe used a different corpus, scale and embedding treatment. This pilot cannot settle how DyT performs at large scale.

## Demonstrate the experiment

With the environment from the [README](README.md), run `pytest -q` to check the implementation and `python target_report.py` to rebuild the comparison table from the saved JSON. Open `targets/cpu/REPORT.md` and explain the learned-versus-frozen difference at steps 20 and 100. With the verified WikiText cache available, `python laptop_check.py` independently retrains one model and compares its metrics to the saved record.
