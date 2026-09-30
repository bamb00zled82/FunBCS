# FunBCS: Function Space Backward-Consistent Sampling

Code for *Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems*. Built on the public
code of [DDIS](https://github.com/neuraloperator/DDIS), which is also the main baseline.

## Setup

```shell
conda create -n funbcs python=3.10 -y && conda activate funbcs
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Data

```shell
for ds in poisson helmholtz ns-nonbounded darcy; do
  python utils/download_dataset.py $ds --output-dir data/DiffPDE
  python utils/download_dataset.py $ds --output-dir data/DiffPDE --test
done
```

## Training

Each task needs a diffusion prior and an FNO surrogate (shown for Darcy; `<dataset>` is `poisson`, `helmholtz`,
`ns-nonbounded` or `darcy`):

```shell
python scripts/train/train.py -c configs/training/darcy.yml --name darcy-prior --seed 42 --wandb offline
WANDB_MODE=offline python scripts/train/training_fno.py -c configs/training/no_surrogate/fno_pad_darcy_forward.yml
```

Copy the results to where the sampling configs expect them:

```shell
mkdir -p checkpoints/darcy
cp exps/<date>-darcy-prior-<id>/network-snapshot-10000000.pkl checkpoints/darcy/prior.pkl
cp exps/no_surrogate/fno_pad/<run>/checkpoint_epoch_500.pth checkpoints/darcy/fno_pad.pth
```

## Sampling

```shell
for pde in poisson helmholtz ns darcy; do
  python scripts/generate/generate_pde.py -c configs/generation/funbcs/${pde}_ac.yaml       # FunBCS-AC
  python scripts/generate/generate_pde.py -c configs/generation/funbcs/${pde}_ef.yaml       # FunBCS-EF
  python scripts/generate/generate_pde.py -c configs/generation/funbcs/${pde}_uniform.yaml  # no scheduling function
  python scripts/generate/generate_pde.py -c configs/generation/ddis/${pde}.yaml            # DDIS
done
```

Results are written to `exps/<run>/metrics.json`. The scheduling function is set by the `schedule` block of each
config (`generation/scheduler.py`); `configs/generation/ddis/<pde>_{ac,ef}.yaml` apply it to DDIS.

## License

CC BY-NC-SA 4.0, as DDIS (see `LICENSE`).
