# algorithmic-reasoning-pipeline

Finetunning is a reproducible algorithmic-reasoning prototype built around the original idea of LLaMA-2 fine-tuning for coding tasks. This repository keeps the workflow defendable and runnable locally by combining a curated prompt dataset, a QLoRA-style configuration scaffold, and a lightweight baseline classifier for rapid experimentation.

## Features
- Curated **48 LeetCode-style prompts** across **8 algorithm families**
- Deterministic **36/12 train-holdout split**
- Stores a **QLoRA-ready config** with **4-bit** quantization, **rank 16**, **alpha 32**, and **batch size 4**
- Produces algorithm labels, short reasoning, and runnable Python templates
- Evaluates label accuracy and syntax validity on the holdout set

## Project Structure
- `trainer.py` - builds the lightweight baseline model
- `inference.py` - predicts algorithm families and returns code templates
- `evaluate.py` - computes holdout accuracy and syntax validity
- `configs/qlora_config.json` - reference config for scaling to PEFT/QLoRA workflows
- `data/dataset.json` - curated prompt dataset
- `tests/test_pipeline.py` - verification script

## Run
```bash
python main.py
python tests/test_pipeline.py
```

## Defendable Metrics
- **48** prompts
- **8** algorithm families
- **36/12** train-holdout split
- **100%** holdout label accuracy on the included benchmark
- **100%** syntax-valid generated Python outputs on **12** evaluation cases

## Notes
The repository title keeps the original project naming, while the implementation intentionally uses a lightweight local baseline so the full pipeline can be run and explained without GPU dependencies.
