# Cross-Species Quality Grading

**A few-shot benchmark for fruit quality assessment on unseen species**
Amr Samir — Master's Thesis, 2026

---

## Research question

> Can a model trained to grade quality (fresh vs. rotten) on some fruit species
> generalise to **species it has never seen**, and **how much does few-shot
> adaptation actually contribute** over direct transfer?

The second half of that question is the one this repository is built to answer
honestly. Because the label set (`fresh` / `rotten`) is *fixed* across species
and only the species changes, nothing about the task logically requires a
support set. So the benchmark leads with the control that settles it:
`zeroshot_supervised` — a plain binary classifier trained on the seen species
and applied to the unseen one with **zero target labels**.

## The task: CSQG

Under Cross-Species Quality Grading the **label semantics are invariant**
("rotten" means the same thing for every fruit) while the **class-conditional
appearance is species-specific** — a rotten banana is brown-black, a rotten
orange grows white-green mould, a rotten grape shrivels. This is a *conditional*
shift in *P(x | y)* with the label set held fixed, a different regime from the
marginal shift that standard cross-domain few-shot benchmarks model.

See [docs/methodology.md](docs/methodology.md) for the formalisation.

## Architecture

![architecture](docs/figures/architecture.png)

Vector version for LaTeX: `docs/figures/architecture.pdf` — regenerate with
`python scripts/make_architecture_figure.py`. Mermaid source and a
component-by-component walkthrough: [docs/architecture.md](docs/architecture.md).

## Quick start

```bash
pip install -r requirements.txt && pip install -e .

# 0. validate the dataset (exits non-zero, naming any missing directory)
python -m fsgrade.cli.check_data --config configs/experiment/main_loso.yaml \
       --data-root /path/to/FruitVision

# 1. end-to-end smoke run: every code path, minutes, CPU
bash scripts/run_all.sh --smoke

# 2. the pivotal control
bash scripts/run_all.sh --stage e1

# 3. everything
bash scripts/run_all.sh --data-root /path/to/FruitVision
```

## Method ladder

Ordered so adjacent rows isolate a single factor. The transfer family shares one
checkpoint per fold, making "does the support set help?" an exact comparison.

| Method | Target labels | Isolates |
|---|---|---|
| `chance` | — | the 50 % floor |
| `nc_pixel` | K | training-free pixel baseline |
| **`zeroshot_supervised`** | **0** | **does the task need a support set at all?** |
| `ncc_supervised` | K | value of the support set, same encoder |
| `finetune_supervised` | K | Chen 2019 / Guo 2020 transfer baseline |
| `siamese`, `matching` | K | episodic metric baselines |
| `protonet`, `protonet_temp`, `ours` | K | prototypical family |
| `clip_text_zeroshot` | **0** | language only, no images of the unseen species |
| `dinov2_ncc/probe`, `clip_ncc/probe` | K | frozen foundation features |
| **`sap`** | K + text | **proposed: species-anchored prototypes** |

### SAP (proposed)

A *K*-shot visual prototype cannot carry the species-conditional appearance
prior when *K* is small — but CLIP's text tower supplies it for free:

```
p_c = normalize( α_K · p_c^visual + (1 − α_K) · p_c^text ),   α_K = K / (K + κ)
```

κ is calibrated on **seen-species validation episodes only**. At K = 0 this
degenerates exactly to zero-shot CLIP, so one model spans the whole shot range.
The falsifiable claim: **the text anchor helps most at low K**.

## What makes the numbers trustworthy

| Guarantee | Mechanism |
|---|---|
| Paired statistics are actually paired | One frozen episode bank replayed byte-identically by every method; misaligned series **raise** instead of being truncated |
| No interval is ambiguous | `MeanCI` cannot be built without `ci_method`, `n` and `unit`; three intervals reported — over episodes, over images, over folds |
| Ablations vary one thing | `assert_single_factor` refuses an arm differing from base in more than the studied factor; the diff is serialized |
| Freeze depth is a real variable | Stage-wise freezing by module identity, parameter ladder asserted in tests |
| Baselines aren't handicapped | Siamese and Matching emit real logits; one shared `Trainer` gives every method the same optimizer, schedule and stopping rule |
| No support/query leakage | Disjoint by construction, enforced at bank-build time |
| No query→support leakage | Support and query encoded in separate passes (verified Δ = 0) |
| Results survive a crash | Predictions streamed to `per_query.csv.gz`; `status.json` records `running`/`ok`/`failed` |
| Any new metric is cheap | Everything recomputable from `per_query.csv.gz` on CPU — no retraining |

## Experiments

| # | Experiment | Purpose |
|---|---|---|
| E1 | Zero-shot supervised transfer | **Does few-shot adaptation buy anything?** |
| E2 | Full baseline ladder on a shared bank | Unconfounded comparison |
| E3 | Leave-one-species-out CV (5 folds) | Headline protocol |
| E4 | Encoder comparison incl. DINOv2 / CLIP | Modern backbones |
| E5 | K-shot curve K ∈ {0,1,3,5,10} | Tests SAP's central claim |
| E6 | Ablations: freeze depth, contrastive, temperature, dropout, GRL | Component attribution |
| E7 | Prompt-template sensitivity | Standard VLM reviewer question |
| E8 | Cross-dataset transfer | Widens a narrow domain gap |
| E9 | Robustness: compression, blur, colour shift, occlusion | Deployment credibility |
| E10 | Error analysis, Grad-CAM | Results chapter depth |
| E11 | C(5,3) split CV | Secondary robustness |

## Repository layout

```
fsgrade/
  config.py seeding.py logging_utils.py env_capture.py
  data/        index.py episodes.py loaders.py
  models/      backbones.py freezing.py episodic.py foundation.py
  methods/     base.py trained.py frozen.py registry.py
  training/    harness.py losses.py grl.py
  evaluation/  metrics.py aggregate.py stats.py runner.py
  io/          results.py
  cli/         check_data.py build_banks.py cache_features.py evaluate.py
configs/       base.yaml + experiment/*.yaml
scripts/       run_all.sh  make_architecture_figure.py
tests/         72 tests, no GPU or dataset required
docs/          methodology.md evaluation_protocol.md architecture.md related_work.md
```

Legacy `src/` and `config.py` are retained so the original notebook still opens;
new work should use `fsgrade/`.

## Documentation

- [docs/methodology.md](docs/methodology.md) — task formalisation, protocol, SAP
- [docs/evaluation_protocol.md](docs/evaluation_protocol.md) — metrics, intervals, significance
- [docs/architecture.md](docs/architecture.md) — components and data flow
- [docs/related_work.md](docs/related_work.md) — positioning and citations
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) — environment, seeds, commands, limitations

## Dataset

FruitVision: 5 species × {fresh, rotten}, **6,978 images**
(3,800 fresh / 3,178 rotten). Verified per-species counts and manifest hash in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

> **Open issue:** the exact Kaggle owner/slug and license still need to be
> identified — the dataset is not yet citable.

## Status

The framework is implemented and verified end to end (72 tests passing, smoke
run green on the real dataset). **The thesis experiments have not been run
yet**, and no result numbers are claimed here. Pre-refactor numbers are
superseded and not comparable — see [REPRODUCIBILITY.md §7](REPRODUCIBILITY.md).
