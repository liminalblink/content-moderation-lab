# Content Moderation Lab

Content Moderation Lab is an MIT-licensed, configuration-driven training environment for text-classification experiments. It is designed to run locally on CPU or CUDA, accept public or private datasets through adapters, train BERT-style classifiers, run small parameter grids, and archive evaluation reports.

## Scope

This repository provides training infrastructure, not a deployed moderation model. It does not decide which content should be prohibited, and it does not make claims about fairness, coverage, or production readiness without dataset-specific evaluation.

## Quick Start

```powershell
uv sync --all-groups
uv run moderation-lab doctor --device auto
uv run moderation-lab train --config configs/example-local.yaml
uv run moderation-lab sweep --config configs/example-sweep.yaml
```

`doctor` reports the selected device, PyTorch CUDA build, GPU name, and available VRAM. On this Windows machine, the project is configured to install the CUDA-enabled PyTorch wheel. Use `--device cpu` for CPU-only runs, or `--device cuda` to fail fast when CUDA is unavailable.

`configs/wiki-toxic-baseline.yaml` is a deliberately bounded first benchmark: 4,096 rows from the dataset's `balanced_train` split, 2,048 validation rows, and one epoch on CUDA. It is useful for validating the pipeline and producing an initial error analysis; it is not a release-quality model.

## Layout

- `configs/`: dataset, model, training, and sweep templates.
- `src/moderation_lab/datasets/`: pluggable local CSV and Hugging Face dataset adapters.
- `src/moderation_lab/models/`: BERT-style model factory.
- `src/moderation_lab/training/`: device selection, training, sweeps, and reports.
- `reports/runs/`: ignored run archives with metrics, confusion matrices, curves, configuration, and provenance.
- `docs/`: dataset licensing, safety, and release guidance.

## Dataset and Base-Model Licensing

MIT covers this repository's code only. Every experiment must record the source, license, access conditions, and attribution for its dataset and base model. Do not publish derived weights under an MIT claim unless the data and base-model licenses permit that distribution. See `docs/licensing.md`.

## Next Repository

The companion `open-moderation-bert` repository is the release surface for documented model artifacts, weights, evaluation summaries, and model cards. Export only runs with complete provenance and approved licensing.