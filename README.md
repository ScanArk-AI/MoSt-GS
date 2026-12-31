<h1 align="center">MoSt-GS</h1>

<h3 align="center">Physics-Based Monocular Reconstruction of Motion and Internal Stress<br>with Gaussian Splatting</h3>

<p align="center">
  Chao He<sup>1,2</sup> &nbsp; Bruce X.B. Yu<sup>3</sup> &nbsp; YuHao Guo<sup>1</sup> &nbsp; Yun Peng<sup>4,2</sup> &nbsp; ChuangWei Liu<sup>4,2</sup> &nbsp; Bo Lu<sup>1</sup>
</p>
<p align="center">
  <sup>1</sup> Soochow University &nbsp; <sup>2</sup> ScanArk, Shanghai &nbsp; <sup>3</sup> Zhejiang University &nbsp; <sup>4</sup> Tongji University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.47768">Paper</a> &nbsp;·&nbsp;
  <a href="https://scanark-ai.github.io/MoSt-GS-page/">Project Page</a> &nbsp;·&nbsp;
  <a href="assets/pipeline.png">Pipeline</a> &nbsp;·&nbsp;
  <a href="docs/installation.md">Installation</a> &nbsp;·&nbsp;
  <a href="docs/reconstruction.md">Reconstruction</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="#license">License</a>
</p>

**MoSt-GS recovers 3D motion, deformation and internal stress from a single moving camera.** When an object hits a surface, its initial shape affects the timing of contact and the way it compresses and rebounds. MoSt-GS uses these visible changes to refine parts of the initial geometry that were hidden at release.

[![MoSt-GS pipeline. Visual Gaussians and material points share a reference space. Differentiable MPM drives rendering and stress recovery. Video losses refine the initial state between rollouts.](assets/pipeline.png)](assets/pipeline.png)

*Figure 2 from the preprint. The Split Roll sequence shows observed images, rendered predictions and scaled stress for visualization.*

## How it works

1. **Build the reference body.** ImageDream and LGM generate a Gaussian prior from the first frame. The foreground mask and metric depth align it to the scene. Particle-based sampling (PBS) fills the interior independently of visual detail. Each Gaussian binds to a cluster of eight material points.
2. **Simulate and render.** Differentiable MPM in Genesis advances the body under gravity and contact. The same deformation gradients transport Gaussian centers and covariances and determine Cauchy stress through the fixed-corotated constitutive law. HexPlane refines visual attributes. Training requires no stress labels.
3. **Recover the initial state.** Image and silhouette gradients reach the initial material points through both the reference bindings and the simulation. The optimizer jointly updates geometry, uniform release velocity and appearance. Between rollouts, visual Gaussians can split, clone or be pruned. Persistent density or volume discrepancies trigger material resampling and rebinding.

## Quick start

1. Follow the [installation guide](docs/installation.md) to set up PyTorch, the CUDA rasterizer, PIDG and Genesis.
2. Prepare one RGB sequence with foreground masks, per-frame calibration and metric depth at release. The [reconstruction guide](docs/reconstruction.md) covers the directory layout, first-frame prior, alignment and PBS initialization.
3. Run the command below from the repository root with your own observations and initialized asset. The example uses the Carrot preset. Fitted MoSt-GS models from the paper are not distributed.

```bash
python scripts/refine_dynamic_gaussians.py \
  --scene data/carrot/scene --asset data/carrot/asset \
  --config configs/carrot.yaml \
  --build-directory build/pidg --output outputs/carrot
```

The trainer saves the fitted asset to `outputs/carrot/final_asset/asset.npz`. See [adaptive sampling](docs/reconstruction.md#adaptive-sampling) for the renewal rule and [stress recovery](docs/reconstruction.md#recover-internal-stress) for computing Cauchy and von Mises stress from your own MPM trajectory.

## Results

The paper evaluates seven simulated impacts. PhysX FEM in NVIDIA Isaac Sim supplies reference trajectories and stresses. Reconstruction uses Genesis MPM. Each sequence has 25 frames from one calibrated moving camera. The main comparisons use a shared LGM prior and known material parameters.

**MoSt-GS results from Table 1** · Four bread impacts

| Sequence | Foreground PSNR ↑ (dB) | Silhouette IoU ↑ (%) | Stress *r* ↑ | Aligned stress error ↓ (%) |
| --- | ---: | ---: | ---: | ---: |
| Fan Loaf · side throw | 29.31 | 98.71 | 0.8922 | 41.85 |
| Split Roll · vertical drop | 28.45 | 98.83 | 0.9979 | 5.90 |
| Box Loaf · tilted drop | 25.35 | 97.51 | 0.9840 | 15.80 |
| Box Loaf · side throw | 27.63 | 98.72 | 0.8810 | 43.55 |

Stress metrics compare the volume-mean von Mises curves over frames 1–24. Aligned error uses one nonnegative scale per method and sequence at evaluation. The exported stresses retain their original magnitude.

## Citation

```bibtex
@misc{he2026mostgs,
  title = {{MoSt-GS}: Physics-Based Monocular Reconstruction of Motion and Internal Stress with Gaussian Splatting},
  author = {He, Chao and Yu, Bruce X.B. and Guo, YuHao and Peng, Yun and Liu, ChuangWei and Lu, Bo},
  year = {2026},
  eprint = {2612.47768},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  doi = {10.48550/arXiv.2612.47768},
  url = {https://arxiv.org/abs/2612.47768}
}
```

## License

The [MoSt-GS Non-Commercial Research License](LICENSE) permits use, modification and redistribution of the original software for non-commercial research only. Commercial use requires separate prior written permission from the relevant rights holders. The paper, figures and [third-party components](docs/installation.md#third-party-dependencies) are outside the scope of this license.

## Acknowledgments

MoSt-GS builds on [Genesis](https://github.com/Genesis-Embodied-AI/Genesis), [RAF](https://github.com/Visual-AI/raf), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [PIDG](https://github.com/SCAILab-USTC/Physics-Informed-Deformable-Gaussian-Splatting), [LGM](https://github.com/3DTopia/LGM) and [ImageDream](https://huggingface.co/ashawkey/imagedream-ipmv-diffusers). We thank their authors. See [third-party dependencies](docs/installation.md#third-party-dependencies) for the source revisions and component boundaries.
