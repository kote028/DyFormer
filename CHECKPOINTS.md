# Checkpoint notes

Each completed local run directory contains a PyTorch last.pt with model, configuration, optimizer, scaler, history and world size. Use torch.load with weights_only=True and trusted files. All weights started from random initialization. These tiny models can emit invalid UTF-8, memorized strings or offensive text. Use for research on training dynamics only.

For the original contributions to the WikiText pilot weights, the distribution terms are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Attribute DyFormer, the [Salesforce WikiText corpus](https://huggingface.co/datasets/Salesforce/wikitext) by Merity et al., and Wikipedia contributors. The transformation consists of deduplication, UTF-8 encoding and training a causal language model. Preserve attribution and indicate modifications. The dataset card has differing version labels in its metadata and licensing section. Check upstream terms before redistributing any underlying material.

CIFAR weights stay local for evaluation. Only metrics, configurations and diagnostic summaries are included for vision. Run `bash reproduce_vision.sh` to regenerate those checkpoints. No grant over third-party data or images is implied. See [Krizhevsky's CIFAR page](https://www.cs.toronto.edu/~kriz/cifar.html). No datasets are packaged.
