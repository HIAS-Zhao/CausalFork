# CausalFork

**CausalFork: Accelerating One-Step Video Super-Resolution with a Shared Decoder Trunk**

**Authors**

Senwei Hu<sup>1</sup>, Yisheng Zhao<sup>1,*</sup>, Hongyi Chen<sup>1</sup>, Yaoqi Liu<sup>2</sup>, Yibo Wang<sup>1</sup>, Hao Zhou<sup>1</sup>, Yinhe Han<sup>2</sup>, Jianyu Wang<sup>1,3,4</sup>

**Affiliations**

1. Hangzhou Institute for Advanced Study, University of Chinese Academy of Sciences, Hangzhou, China
2. State Key Lab of Processors, Institute of Computing Technology, Chinese Academy of Sciences, Beijing, China
3. University of Chinese Academy of Sciences, Beijing, China
4. Shanghai Institute of Technical Physics, Chinese Academy of Sciences, Shanghai, China

<sup>*</sup>Corresponding author: Yisheng Zhao

CausalFork performs 4x video super-resolution with a frozen one-step denoiser. Direct predicts posterior moments from low-resolution RGB. ForkHead and the original synthesis layers share the decoder's temporal features, so switching heads can recover detail without a second denoising pass.

![Shared trunk and runtime decisions](assets/architecture.png)

## Main Results

The four benchmarks cover 85 videos, 240 windows and 4,578 delivered frames. Quality scores average the 45 paired videos. SeedVR2 speedups use Native as the baseline (Fig. 1). DOVE speedups use Exact (Table V).

| Backbone | Policy | Speedup | PSNR (dB) ↑ | LPIPS ↓ | DISTS ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| SeedVR2-7B | Fast-Exact | 2.21× | 23.858 | 0.30249 | 0.13320 |
| SeedVR2-7B | Fast | 6.69× | 24.780 | 0.28060 | 0.13644 |
| SeedVR2-7B | **Balanced** | **4.96×** | 24.659 | 0.28320 | 0.13631 |
| SeedVR2-7B | Checked | 2.70× | 24.142 | 0.29561 | 0.13390 |
| DOVE | Exact | 1.00× | 24.66 | 0.339 | 0.172 |
| DOVE | **Fast** | **5.84×** | 24.79 | 0.311 | 0.161 |
| DOVE | Balanced | 1.72× | 24.67 | 0.330 | 0.169 |
| DOVE | Checked | 1.16× | 24.63 | 0.337 | 0.172 |

On the RTX PRO 6000 Blackwell, SeedVR2-7B Balanced processes HD-1080p at 6.65 FPS and YouHQ40 at 3.80 FPS (Table I). In the matched run across all four datasets, Balanced takes 628.15 s and Fast-Exact takes 1,339.17 s (2.13×). Both peak at 50.02 GiB (Table II). DOVE Balanced and Checked reach pooled Patch-FID@299 of 44.59 and 46.42 (Table V).

## Quick start

Use Python 3.10 or newer. From the repository root, install the core package and check the two learned modules on CPU.

```bash
python -m pip install -e ".[test]"
python -m pytest -q tests/test_causalfork.py
python infer.py --dry-run
python infer.py --backbone dove --dry-run
(cd checkpoints && sha256sum -c SHA256SUMS)
```

The dry run loads both student checkpoints and supplies a synthetic trunk. For full inference, use a BF16-capable CUDA GPU and separate Python environments for the two backbones. The paper uses PyTorch 2.8.0, torchvision 0.23.0 and CUDA 12.8. Install a matching PyTorch and torchvision pair first.

| Environment | Install from the CausalFork root |
| --- | --- |
| SeedVR2 | `python -m pip install -r requirements-seedvr2.txt` (Diffusers 0.29.1) |
| DOVE | `python -m pip install -r requirements-dove.txt` (Diffusers 0.33.1) |
| Training and evaluation | `python -m pip install -r requirements-eval.txt` |
| Training, evaluation and tests | `python -m pip install -r requirements.txt` |

## Weights

| Backbone | Direct | ForkHead |
| --- | --- | --- |
| SeedVR2-7B and 3B | [96 tensors](checkpoints/seedvr2_direct.safetensors) | [71 tensors](checkpoints/seedvr2_fork_head.safetensors) |
| DOVE | [96 tensors](checkpoints/dove_direct.safetensors) | [71 tensors](checkpoints/dove_fork_head.safetensors) |

Each pair contains 14,927,776 encoder and 3,155,923 head parameters, or 18,083,699 total. Files contain FP32 exponential moving averages only. See [SHA256SUMS](checkpoints/SHA256SUMS). The two SeedVR2 scales share a pair. DOVE uses separate weights.

## Inference

Use a local video or a folder of naturally sorted frames. Each command creates a new directory of numbered RGB8 PNGs. The pipeline buffers 21 frames and uses seed `666 + 21 * window_index`. An overlapping last window emits only new frames. Short inputs repeat their final frame for processing. By default, inputs are reflection-padded to multiples of four and cropped back to the full 4× output. YouHQ40 and general 270 × 480 clips retain all rows. Padding one row on each side gives 272 × 480 internally and 1080 × 1920 on delivery. For **HD-1080p**, add `--hd-active-crop` to select 268 × 480 active pixels from 270 × 480 inputs and deliver 1072 × 1920. Dimensions are height × width.

### SeedVR2

Use the [SeedVR checkout](https://github.com/ByteDance-Seed/SeedVR/tree/e4de8c24441a67e1b7df56abea10645059bb1185) with `configs_7b`, `configs_3b` and `pos_emb.pt`. The [upstream dependencies](https://github.com/ByteDance-Seed/SeedVR/blob/e4de8c24441a67e1b7df56abea10645059bb1185/requirements.txt) use Diffusers 0.29.1 and Transformers 4.38.2. Use the SeedVR2 requirements above, then install [NVIDIA Apex](https://github.com/NVIDIA/apex) with CUDA extensions and [FlashAttention](https://github.com/Dao-AILab/flash-attention) against the same CUDA toolkit and PyTorch build. The optimized codec uses Triton.

Place `ema_vae.pth` and the selected denoiser in the weights directory. Use `seedvr2_ema_7b.pth` from [SeedVR2-7B at eb0c4281](https://huggingface.co/ByteDance-Seed/SeedVR2-7B/tree/eb0c4281) or `seedvr2_ema_3b.pth` from [SeedVR2-3B at 37255ff8](https://huggingface.co/ByteDance-Seed/SeedVR2-3B/tree/37255ff8). Fast-Exact and original-head recovery automatically reuse spatial projections and stream the final decoder stage when a full layer exceeds 12 GiB and the convolution groups permit streaming.

Set the four environment variables below to absolute local paths. Launch from the SeedVR checkout so the upstream configuration and prompt are available.

```bash
# CF points to this repository. SEEDVR points to the upstream checkout.
# WEIGHTS points to the backbone weights. LR points to the input clip.
cd "$SEEDVR"
PYTHONPATH="$SEEDVR" torchrun --standalone --nproc-per-node=1 "$CF/infer.py" \
  --backbone seedvr2-7b --weights "$WEIGHTS" --policy balanced \
  --input "$LR" --output "$CF/outputs/seed"
```

Use `--backbone seedvr2-3b` for the smaller denoiser. Checked inherits a head within a shot. Pass `--no-inherit-shots` to probe every window.

### DOVE

Assemble four directories from the following releases.

```text
weights/dove/
├── transformer/       # ZhengChen1999/DOVE @ 55ea86b7
├── scheduler/         # ZhengChen1999/DOVE @ 55ea86b7
├── vae/               # zai-org/CogVideoX1.5-5B @ fdc5267c
└── prompt_embeddings/
    └── e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors
```

Copy the transformer and scheduler from [DOVE](https://huggingface.co/ZhengChen1999/DOVE/tree/55ea86b7b2fbad77019a300e785b7fe1be065924), the complete VAE from [CogVideoX1.5-5B](https://huggingface.co/zai-org/CogVideoX1.5-5B/tree/fdc5267c90b5c06492985b966e43aae984e189e0/vae), and the single [empty-prompt file](https://github.com/zhengchen1999/DOVE/tree/c00fa74bcf4bc656100ee45621f06ec48ab47bca/pretrained_models/prompt_embeddings) from DOVE's official `pretrained_models/prompt_embeddings/` directory. Its `prompt_embedding` tensor has shape 226 × 4096 and BF16 precision.

```bash
python infer.py --backbone dove --weights weights/dove --policy checked \
  --input sample.mp4 --output outputs/dove
```

| Policy | Decision |
| --- | --- |
| `fast_exact` (SeedVR2) or `exact` (DOVE) | Run the optimized original codec. |
| `fast` | Use Direct and ForkHead throughout. |
| `balanced` | Screen the LR window, then compare heads on frame zero. Keep the frame-zero probe output and 20 student frames, switch to original synthesis on the same trunk, or restart with the same noise. |
| `checked` | Check the first posterior mean and use five original frames on a successful prefix probe. A failed decoder check selects original synthesis. |

Balanced uses scale 1 on SeedVR2 and 1.04 on DOVE. Checked uses relative RMS limits 0.19804663956165314 and 0.12 and prefix thresholds 33.42 and 35.6 dB, respectively. DOVE checks each window. It retains the first nine decoded frames for cache continuation.

![Paper latency breakdown and speedup](assets/latency_speedup.png)

## Training

Both CLIs read one safetensors file per training window from a directory. Generate targets offline using the frozen backbone with its original encoder. Keep training scenes separate from evaluation. Supply the following tensors with batch size one for 5D tensors.

| Key | Trainer | Layout |
| --- | --- | --- |
| `lr` | Both | RGB8, 21 x H x W x 3. Use active rows for ForkHead and DOVE. For SeedVR2 Direct retain the original 270 HD rows for context statistics. |
| `moments` | Direct | Unscaled mean then log variance, 1 x 32 x T x h x w |
| `latent` | ForkHead | Decoder input after denoising, 1 x 16 x T x h x w |
| `trunk` | ForkHead | Full features with bias applied, 1 x 512 x (2T-1) x 2h x 2w. Use blended tiles for DOVE. |
| `teacher`, `gt` | ForkHead | Original decoder RGB8 and paired ground truth, each 21 x 4H x 4W x 3 |

Use six latent planes for SeedVR2 and seven for DOVE. Spatial latent dimensions are half the active LR grid for SeedVR2 and half the grid padded to multiples of 16 for DOVE. Keep full-frame statistics when drawing crops. Sort SeedVR2 cache filenames by source and then by block (four windows per source). Direct refreshes 16 of 32 windows every 250 steps and samples two windows per resolution for whole-frame refinement. DOVE draws head patches from two fixed 80 × 80 regions per window. For SeedVR2, omit `--init` to train the prior with teacher-only Charbonnier loss (10,000 updates, 64 patches, cosine learning rate 3e-4 to 1e-5, EMA 0.998). Pass the prior via `--init` for Mixed-GT refinement (4,000 updates, 48 patches, 1e-4 to 5e-6, EMA 0.997).

```bash
python -m causalfork.training.train_direct --backbone seedvr2 \
  --data data/direct --output outputs/direct.safetensors
python -m causalfork.training.train_fork_head --backbone seedvr2 \
  --data data/head --output outputs/prior.safetensors
python -m causalfork.training.train_fork_head --backbone seedvr2 \
  --data data/head --init outputs/prior.safetensors --output outputs/head.safetensors
```

For DOVE use `--backbone dove` and omit `--init`. Direct runs 5,000 crop updates then initializes whole-window refinement from the crop EMA for 1,500 updates (DOVE 1,200). Mixed-GT draws 256 x 256 HR patches and optimizes the mean of losses against teacher and GT separately. Each includes Charbonnier, SSIM, AlexNet LPIPS and DISTS with weights 1, 0.24, 0.35 and 0.15. DOVE uses 10,000 updates of eight patches. Gradients accumulate across microbatches before clipping and AdamW. The trainers save final EMA tensors. Use `--dry-run` for a synthetic forward and backward pass without perceptual networks.

## Evaluation

Arrange aligned frames as `ROOT/DATASET/VIDEO/FRAME.png` under each of the LR, SR and GT roots. Use the same sequence names and frame order. The supported folders are `UDM10`, `HD-1080p`, `REDS30` and `YouHQ40`. YouHQ40 has no GT. Evaluate delivered frames once, including the new part of each tail.

```bash
python evaluate.py --lr data/lr --sr outputs/sr --gt data/gt \
  --reference outputs/exact --output scores.json
python evaluate.py --lr data/lr --sr outputs/sr --dataset YouHQ40 --basic
```

Full evaluation loads pretrained metric networks, which may download weights on first use. JSON output includes video means, dataset means, centered nonoverlapping Patch-FID@299 and resized Frame FID. Paired scores use RGB PSNR, valid-window SSIM, LPIPS and DISTS. Blind scores use PyIQA on every frame plus stride-three MUSIQ. s-DeltaLP measures adjacent SR LPIPS. Warping error uses bidirectional Farneback flow on LR and averages RGB8 errors over consecutive pairs, including joins. Use `--basic` for PSNR, SSIM and warping error without neural metrics.

Use `--reference` with matching Fast-Exact or Exact frames from the same windows and seeds. Each full window reports tile-mean PSNR for frames 0–4, 5–20 and 16–20. The segment score is their minimum. Overlapping tails use the last five newly delivered frames for segment scoring. Pooled PSNR uses every delivered RGB value in the window. The output counts `segment_misses` and `pooled_misses` below 26 and 30 dB, including separate full and tail counts.

In dataset and `overall` summaries, `warp_video_mean` weights videos equally, as in Table V. The `warp` score (`warp_pair_mean`) weights valid adjacent pairs equally across clips, as in Supplementary Table XIII. Each video reports separate counts of valid pairs for `warp` and `s_delta_lp`, and each metric uses its own count for pooling. The two `pooled_paired_*` FIDs merge feature statistics across all paired datasets. Undefined metrics appear as JSON `null`. Use `--output` to save the report, or omit it for JSON on stdout.

## Citation

```bibtex
@misc{hu2026causalfork,
  author = {Hu, Senwei and Zhao, Yisheng and Chen, Hongyi and Liu, Yaoqi and Wang, Yibo and Zhou, Hao and Han, Yinhe and Wang, Jianyu},
  title = {{CausalFork}: Accelerating One-Step Video Super-Resolution with a Shared Decoder Trunk},
  year = {2026},
  howpublished = {\url{https://github.com/HIAS-Zhao/CausalFork}}
}
```

## Acknowledgments

We thank the authors of SeedVR2, DOVE, CogVideoX and the benchmark datasets for releasing their work. This work was supported in part by the National Key Research and Development Program of China (2022YFB3902802), the National Natural Science Foundation of China (62025404) and the Beijing Natural Science Foundation (L241013, L258047).

## License

Copyright 2026 The CausalFork Authors. CausalFork is released under the [Apache License 2.0](LICENSE). Upstream backbones, third-party weights, metric networks and datasets remain under their respective licenses.
