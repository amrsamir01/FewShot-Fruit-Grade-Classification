# Cross-Species Fruit Quality Grading via Few-Shot Prototypical Networks

**Author:** Amr Samir — Master's Thesis, 2026

## Research Question

Can a few-shot learning model trained to grade the quality (fresh vs. rotten) of
*seen* fruit species generalise to **unseen** species without retraining?

| Training (Seen) | Testing (Unseen) |
|------------------|-------------------|
| Apple, Banana, Grape | Mango, Orange |

## Repository Structure

```
├── config.py                 # Centralised hyper-parameters & paths
├── src/
│   ├── __init__.py
│   ├── transforms.py         # Image augmentation pipelines
│   ├── dataset.py            # FruitQualityDataset + EpisodicDataLoader
│   ├── models.py             # PrototypicalNetwork + baselines
│   ├── losses.py             # PrototypicalLoss (CE + contrastive)
│   ├── train.py              # Training loop, evaluation, EarlyStopping
│   ├── experiments.py        # Ablations, baselines, cross-validation, stats
│   └── visualization.py      # Training curves, t-SNE, confusion matrices
├── notebooks/
│   └── main_experiment.ipynb # Thin notebook that orchestrates everything
├── checkpoints/              # Saved model weights (git-ignored)
├── results/                  # Generated figures & tables (git-ignored)
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Clone
git clone https://github.com/amrsamir01/FewShot-Fruit-Grade-Classification.git
cd FewShot-Fruit-Grade-Classification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place FruitVision dataset at ~/Desktop/Amr Samir/FruitVision/
#    (or edit config.py to point to your data)

# 4. Run the notebook
jupyter notebook notebooks/main_experiment.ipynb
```

## Dataset Layout

The [FruitVision](https://www.kaggle.com/) dataset should follow this structure:

```
FruitVision/
├── apple/
│   ├── fresh/
│   └── rotten/
├── banana/
│   ├── fresh/
│   └── rotten/
├── grape/   ...
├── mango/   ...
└── orange/  ...
```

## Method

- **Backbone:** ResNet-18 (ImageNet-pretrained, early layers frozen)
- **Metric Learning:** Prototypical Networks with learnable temperature scaling
- **Losses:** Cross-entropy + supervised contrastive (λ = 0.1)
- **Training:** 5-shot, 15-query episodes, AdamW with warmup + cosine LR
- **Evaluation:** 600 fresh episodes on unseen species, with 95 % confidence intervals

## Experiments

| # | Experiment | Purpose |
|---|-----------|---------|
| 1 | Main evaluation | Accuracy on unseen mango & orange |
| 2 | N-shot ablation | 1, 3, 5, 10-shot comparison |
| 3 | FSL baselines | Siamese, Matching Net, vanilla ProtoNet |
| 4 | Single-species baselines | Train on one fruit → test on unseen |
| 5 | Backbone ablation | ResNet-18 vs ResNet-50 vs EfficientNet-B0 |
| 6 | Component ablation | Remove contrastive / temperature / freeze / dropout |
| 7 | Cross-validation | All C(5,3) = 10 species splits |
| 8 | Statistical significance | Paired t-test + Wilcoxon signed-rank |

## Literature Search (MCP)

`.mcp.json` registers three MCP servers for the thesis literature review. To
install them:

```bash
pip install uv
uv tool install "arxiv-mcp-server[pdf]"   # arXiv search + local paper library
uv tool install paper-search-mcp          # Crossref, PubMed, Google Scholar, PDF downloads
npm install -g openalex-mcp               # OpenAlex catalogue: citations, venues, topics
```

Downloaded arXiv papers are written to `research/papers/` (git-ignored).

