# Luen-Mamba

This repository is reorganized as a single-model project.
Only the Luen-Mamba path based on `module_LumbaBlock` is kept.

## Repository Focus

- Main model: `src/components/module_LumbaBlock.py`
- Core SSM implementation dependency: `src/components/module_deltaLsize_1xn_in_x_proj.py`
- Data loading and preprocessing utilities: `src/utils/`
- Unified train/test package: `luen_mamba/`
- Main notebook retained: `notebooks/dem_UpperLimb_1DOF_SFE_00.ipynb`

## Structure

- `luen_mamba/config.py`: data and training config dataclasses.
- `luen_mamba/data.py`: dataset builder from data path prefixes.
- `luen_mamba/model.py`: `SequenceLuenModel` using `KamBlock`.
- `luen_mamba/trainer.py`: training loop and evaluation.
- `luen_mamba/plotting.py`: simple prediction/loss plotting helpers.
- `luen_mamba/cli.py`: command-line entry for training and testing.
- `scripts/train_luen_mamba.py`: training launcher.
- `scripts/test_luen_mamba.py`: quick pipeline sanity test.

## Quick Start

Create and use conda environment `yk_quan`:

```bash
conda create -n yk_quan python=3.11 -y
conda activate yk_quan
```

Install dependencies:

```bash
pip install -r requirements.txt
```

One-command end-to-end pipeline (read/process/train/test/plot):

```bash
python scripts/run_luen_mamba_pipeline.py --data datas/yk_exp_20250116_1/exp10_TouchLeftArm/yk_exp_250116_19 --epochs 100 --lr 1e-3 --batch-size 512 --save-dir results/luen_mamba
```

Train only:

```bash
python scripts/train_luen_mamba.py --data datas/yk_exp_20250116_1/exp10_TouchLeftArm/yk_exp_250116_19 --epochs 200 --lr 1e-3 --batch-size 512
```

Quick test (pipeline sanity check):

```bash
python scripts/test_luen_mamba.py --data datas/yk_exp_20250116_1/exp10_TouchLeftArm/yk_exp_250116_19 --batch-size 512
```

## Minimal Script Set

- `scripts/run_luen_mamba_pipeline.py`: full workflow with plotting.
- `scripts/train_luen_mamba.py`: training entry.
- `scripts/test_luen_mamba.py`: quick evaluation check.