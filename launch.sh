#!/bin/bash
set -euo pipefail
mkdir -p data
for s in train test validation; do
    if ! test -s data/$s.parquet; then
        curl --retry 3 -fsSL "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/$s-00000-of-00001.parquet" -o data/$s.parquet
    fi
done
sha256sum -c manifest.sha256
python corpus.py wiki2
sha256sum -c cache.sha256
pytest -q
python sweep.py pilot
python sweep.py ablate
python bench.py
python verify.py
python summarize.py
python diagnose.py
