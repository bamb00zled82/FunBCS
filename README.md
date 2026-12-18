<h1 align="center">Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems [ICLR 2027]</h1> 

<p align="center">
  <a href="https://yidapan.org/">Yidan Pan</a><sup>1,†</sup>·
  <a href="https://ashiqwisc.github.io/">Muhammad H. Ashiq</a><sup>1,†</sup>·
  <a href="https://sites.google.com/view/jcy132">Chanyong Jung</a><sup>1</sup>·
  <a href="https://umjiayx.github.io/">Yixuan Jia</a><sup>1</sup>·
  <a href="https://cnls.lanl.gov/external/people/Jonah_Miller.php">Jonah M. Miller</a><sup>2,1</sup>·
  <a href="https://qingqu.engin.umich.edu/">Qing Qu</a><sup>1,‡</sup>·
  <a href="https://sites.google.com/view/ismailalkhouri/about">Ismail Alkhouri</a><sup>2,1,‡</sup>·
</p>

<p align="center">
  <sup>1</sup>University of Michigan &nbsp;&nbsp;
  <sup>2</sup>Los Alamos National Laboratory &nbsp;&nbsp;
  <sup>†</sup>Joint first author &nbsp;&nbsp;
  <sup>‡</sup>Joint last author 
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.04624">
    <img src="https://img.shields.io/badge/arXiv-2610.04624-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://www.alphaxiv.org/abs/2610.04624">
    <img src="https://img.shields.io/badge/alphaXiv-2610.04624-ff6b6b.svg" alt="alphaXiv">
  </a>
  <a href="https://yidapan.org/funbcs-website/">
    <img src="https://img.shields.io/badge/Website-FunBCS-2ea44f.svg" alt="Website">
  </a>
</p>

## Abstract

Recovering Partial Differential Equation (PDE) coefficient fields from extremely sparse observations is a severely ill-posed inverse problem for which generative machine learning methods (e.g., diffusion models) have become a leading way to encode the prior. Recent state-of-the-art diffusion solvers lift these priors to function spaces, finding a physics-consistent reconstruction in the output space of the diffusion denoiser. We prove that, in a discontinuous PDE setting, output space methods can result in failure to appropriately minimize the unobserved error with the correct coefficient field. Consequently, we propose **Fun**ction space **B**ackward-**C**onsistent **S**ampling (**FunBCS**), an \textit{input space} optimization approach for solving PDE problems which aims to find the best input such that the denoiser reconstruction is physics-consistent. We then prove that FunBCS appropriately minimizes the unobserved error, unlike output space optimization methods. Per our theoretical analysis, we also provide insights on how to dynamically allocate the number of input space optimization steps used throughout the sampling process. Our evaluations, across four PDE inverse problems (including the discontinuous Darcy flow), demonstrate that FunBCS reduces the reconstruction error by $27$--$64\%$ while running $1.4$--$2.1\times$ faster when compared to the current state-of-the-art. 

<p align="center">
  <img src="assets/main.svg" width="800">
</p>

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

Note that this codebase is built on the public
code of [DDIS](https://github.com/neuraloperator/DDIS), which is also the main baseline.

## License

CC BY-NC-SA 4.0, as DDIS (see `LICENSE`).
