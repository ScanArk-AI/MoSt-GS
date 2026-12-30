# Installation

Use Linux with an NVIDIA GPU for Genesis and the CUDA rasterizer. Run all commands from the repository root after cloning. Only the first-frame generator needs the optional LGM environment.

## Reconstruction environment

Reconstruction was tested with Python 3.11, PyTorch 2.14.1+cu130, NumPy 2.4.6, SciPy 1.17.1, Genesis 0.4.7 and Quadrants 0.8.0 on a GeForce RTX 5080. These are the versions observed on the experiment machine. Choose a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your GPU. The CUDA extensions also require a matching toolkit with `nvcc` and a supported host C++ compiler.

```bash
git clone https://github.com/ScanArk-AI/MoSt-GS.git
cd MoSt-GS
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools wheel ninja
```

Install CUDA-enabled PyTorch in this environment before continuing. Check the runtime and compiler separately.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvcc --version
python -m pip install -e '.[export]'
```

The `export` extra provides mesh processing for the optional twin export.

### Gaussian refinement

The trainer imports the Gaussian optimizer from PIDG. Keep this checkout under `external/pidg`. The spherical harmonics evaluator uses the same location.

```bash
mkdir -p external
git clone https://github.com/SCAILab-USTC/Physics-Informed-Deformable-Gaussian-Splatting.git external/pidg
git -C external/pidg checkout b77fd2107a50c875d7219bb4f82388d5e5ea1319
python -m pip install --no-build-isolation ./external/pidg/submodules/simple-knn
```

### CUDA rasterizer

```bash
git clone https://github.com/graphdeco-inria/diff-gaussian-rasterization.git external/rasterizer
git -C external/rasterizer checkout 9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0
git -C external/rasterizer submodule update --init --recursive
python -m pip install --no-build-isolation ./external/rasterizer
```

### Differentiable MPM

Use the Genesis source in this revision of RAF. The bridge relies on its differentiable `PointCloud` interface, MPM state access and fixed-plane contact kernels.

```bash
git clone https://github.com/Visual-AI/raf.git external/raf
git -C external/raf checkout 050ef134b4f7a675e6f4ee19eb0c967e166ee51d
python -m pip install -e ./external/raf/third_party/genesis-world
```

## Check the installation

```bash
python -m unittest discover -s tests -v
python -c "import genesis, diff_gaussian_rasterization, simple_knn"
```

Unit tests cover the solid prior, particle sampling, reference bindings, adaptive resampling, covariance transport, gradient paths, stress recovery and evaluation. The tests run on CPU with PyTorch and the pinned PIDG source checkout. The import check requires the reconstruction environment. See [Fit the object](reconstruction.md#fit-the-object) for a run that exercises the GPU simulator and renderer together.

## Optional first-frame prior

You can start from aligned metric Gaussians or a clustered asset and skip this section. Otherwise, create a separate environment for ImageDream and LGM. Install compatible PyTorch, torchvision and xFormers builds. The inference environment used Python 3.10, PyTorch 2.9.1+cu130, torchvision 0.24.1+cu130 and xFormers 0.0.33.post2.

```bash
mkdir -p external
git clone https://github.com/3DTopia/LGM.git external/lgm
git -C external/lgm checkout fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c
```

In the LGM environment, install the Python dependencies and the Gaussian rasterizer required by the LGM imports. The script calls `forward_gaussians` directly. The [LGM installation guide](https://github.com/3DTopia/LGM/tree/fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c) describes its full environment. For the inference path, the following package versions were used.

```bash
python -m pip install -e .
python -m pip install diffusers==0.27.2 transformers==4.38.2 huggingface-hub==0.25.2 \
  safetensors==0.4.5 accelerate==0.28.0 kiui==0.2.14 tyro==0.8.14 einops==0.8.2
python -m pip install --no-build-isolation ./external/rasterizer
```

Obtain [ImageDream](https://huggingface.co/ashawkey/imagedream-ipmv-diffusers) as a complete local model directory and [LGM](https://huggingface.co/ashawkey/LGM) as `model_fp16_fixrot.safetensors`. Set `IMAGEDREAM_DIR` and `LGM_CHECKPOINT` to those paths before running the [prior generator](reconstruction.md#generate-and-align-the-prior).

## Third-party dependencies

The repository contains MoSt-GS adapters for [PIDG](https://github.com/SCAILab-USTC/Physics-Informed-Deformable-Gaussian-Splatting/tree/b77fd2107a50c875d7219bb4f82388d5e5ea1319), the [Graphdeco rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization/tree/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0) and [Genesis in RAF](https://github.com/Visual-AI/raf/tree/050ef134b4f7a675e6f4ee19eb0c967e166ee51d/third_party/genesis-world). Obtain external sources, pretrained weights, OmniObject3D assets and simulation software from their respective providers. Each component retains its own terms. Figure 2 from the MoSt-GS preprint is included for reference.

[Back to MoSt-GS](../README.md) · [Prepare observations](reconstruction.md)
