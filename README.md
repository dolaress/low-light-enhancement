# Low Light Enhancement

This project provides a pipeline for Low Light Image Enhancement using classical methods (CLAHE, Gamma Correction) and deep learning models (Zero-DCE, EnlightenGAN).

## Structure
- `src/pipeline.py`: Main script to process images.
- `data/`: Contains input images (e.g., `data/low/`).
- `outputs/`: Contains the enhanced outputs and comparison grids.

## Getting Started

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the pipeline:
```bash
python src/pipeline.py
```
