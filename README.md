# TDHNR: Temporal Dynamic Hypergraph News Recommendation

Official PyTorch implementation of **TDHNR** (Temporal Dynamic Hypergraph-based News Recommendation), submitted to *Knowledge-Based Systems*.

**Paper:** *Modeling Temporal Evolution of User Interests via Dynamic-Weight Hypergraph Learning for News Recommendation*

## Highlights
- Sliding-window personalized hypergraphs with temporal–popularity incidence weights
- Attention-enhanced controlled diffusion (HDSODE) for high-order interest propagation
- Cross-window semantic-consistency fusion for long-/short-term interest balance
- Candidate-aware co-attention encoding

## Requirements
- Python >= 3.8
- PyTorch (CUDA recommended)
- See `requirements.txt`

## Datasets
- [MIND](https://msnews.github.io/) (MIND-small)
- [Adressa](http://reclab.idi.ntnu.no/dataset/) (1-week)

Place dataset files following the paths configured in `Hypers.py` / data-generation scripts.

## Quick Start
```bash
# 1) Generate sliding-window samples (example for MIND)
python generate_caum_windows.py

# 2) Train
python main.py

# 3) Evaluate
python test.py
```

Key switches in `Hypers.py`:
- `TRAIN_JOINT_SCORING` / `JOINT_CANDIDATE_SCORING`: joint vs per-candidate scoring
- `TRAIN_LOSS`: `caum_softmax` (default) or `bpr`
- Window / npratio / diffusion coefficients

## Citation
If you find this repository useful, please cite our paper (to appear in *Knowledge-Based Systems*).

## License
For academic research use. Please contact the authors for other uses.
