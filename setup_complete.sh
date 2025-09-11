#!/bin/bash
set -e

# Install UV
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# Python environment
uv sync --extra dev --extra gpu --extra spacy-models


# Data directories
mkdir -p data/COCO/all_images
mkdir -p data/VALSE

# COCO images
cd data/COCO
if [ ! -f "val2014.zip" ]; then
    wget -c --progress=bar --tries=3 http://images.cocodataset.org/zips/val2014.zip
fi
if [ ! -d "val2014" ]; then
    # Parallel unzip if available, fallback to regular unzip
    if command -v 7z &> /dev/null; then
        7z x val2014.zip -y > /dev/null
    else
        unzip -qq val2014.zip
    fi
fi
# Parallel copy with xargs
find val2014 -name "*.jpg" -print0 | xargs -0 -P $(nproc) -I {} cp {} all_images/
cd ../..

# VALSE dataset
cd data
if [ ! -d "VALSE/.git" ]; then
    git clone https://github.com/Heidelberg-NLP/VALSE.git
else
    cd VALSE && git pull && cd ..
fi
cd ..

# Test
uv run python -c "import torch, transformers, spacy, slicer; print('OK')"
uv run python run-valse-mm-shap-vlm_decoders.py foil_it mplug-owl3-2b 2 1 data/