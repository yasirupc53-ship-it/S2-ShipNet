# S²-ShipNet Stage 1 V2 — train-only masked SAR reconstruction

This independent implementation preserves all existing V1 files and the source datasets. It is a candidate for the manuscript's Stage 1, not a verified replica of undocumented original code. Full GPU verification and pilot training must precede the scientific run.

## Locked dataset and protocol

| Source | Training use |
|---|---:|
| Final real training images | 676 |
| Synthetic pilot images | 20 |
| Synthetic batch images | 908 |
| Total Stage 1 | 1,604 |
| Real validation images (excluded) | 149 |
| Real test images (excluded) | 147 |

The authoritative real dataset contains 972 images. The synthetic dataset contains 928 images. The combined dataset contains 1,900 images. Only training images are supplied to Stage 1. Existing manifest and pool report are used without editing. Source paths from Windows are rebased to the supplied project root; paths, SHA-256, counts, real-image provenance and image metadata are checked. The training loader never opens label files. No new image files, crops, augmentation, or source-dataset changes are made.

## Architecture and implementation decisions

The paper's Stage 1 contains patch tokenization (Eq. 6), scattering saliency/Top-k token selection (Eq. 7–8), Mamba encoding and projection (Eq. 9–10), masked reconstruction (Eq. 11) and L2 reconstruction loss (Eq. 12).

V2 uses the actual Mamba package, visible tokens in raster order, positional embeddings, and a contextual reconstruction decoder. Unlike a per-token MLP applied to independent masked placeholders, the masked queries explicitly attend to visible encoded context. The encoder never sees the raw masked intensity patches. The selection itself does depend on the full image's saliency, as specified by the selection procedure; target-dependent selection can reveal information about which patches are masked.

Numerical implementation choices where the paper is underspecified: 16×16 patches, exactly 50% retained (2,048 of 4,096 tokens at 1024px), saliency equal to 0.5 times the normalized patch mean plus 0.5 times the average of the brightest 10% of pixels, stable tie-breaking by original raster position, 192-dimensional encoder, four residual Mamba layers, state dimension 16, convolution width 4, expansion 2; decoder dimension 192, two cross-attention/MLP blocks, six heads. The saliency formula is an intensity-based heuristic and is not an estimate of calibrated backscatter coefficients. It is fixed rather than trained; the hard Top-k selection itself is non-differentiable. The decoder design is a concrete choice, not a claim that the paper specifies cross-attention. The paper's L2 objective is implemented as the mean squared error over the masked intensities (squared L2 divided by number of target values). This is not the unsquared Euclidean norm.

Intensity preprocessing: grayscale normalized to [0,1] using 8-bit / 255 or nonnegative 16-bit integer / 65535; RGB/RGBA/palette converted to grayscale. Bilinear resize to 1024×1024, no additional augmentation. Unsupported modes fail. Learned 2D raster position embeddings are fixed to the configured input grid. The paper's numerical training settings are retained: 1024 input, 300 epochs, batch size 1, Adam, learning rate 1e-4 and weight decay 1e-4. Seed 42, float32, no learning-rate scheduler, no TF32 and worker count 0 are implementation choices; custom CUDA kernels may not reproduce bitwise-identical results. The training objective does not use validation/test images or labels.

## Usage (Ubuntu WSL, from the existing Windows project root)

Activate the previously verified NVIDIA/Mamba environment:

```bash
cd /mnt/c/PythonProjects/S2-ShipNet-Code
source ~/s2shipnet_env/.venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
```

Optional portable data-loader regression tests (temporary generated tiny fixture images only):

```bash
python -m unittest s2shipnet_stage1_architecture_v2.tests.test_data_contract -v
```

Mandatory real-data and real-Mamba GPU verification:

```bash
python -m s2shipnet_stage1_architecture_v2.tests.verify_architecture
```

It checks all 1,604 hashes and image decoding, exact Top-k ordering and mask coverage, patch roundtrip, reconstruction context dependency, finite and nonzero module gradients, and GPU memory at 1024px on one real and one synthetic image. It writes a unique verification directory, prints the report path, and records failure if a check fails. Do not commence training when verification fails.

After verification passes, run a separate 16-step pilot:

```bash
VERIFY=$(find results/stage1_v2/verification -name verification_report.json | sort | tail -n 1)
python -m s2shipnet_stage1_architecture_v2.scripts.train_stage1 --verification "$VERIFY" --pilot-steps 16
```

Pilot checkpoints never initialize the full experiment. Review pilot loss, timing, memory and completion status. The paper run has 481,200 optimizer steps (1,604 × 300); estimate duration using actual pilot timing rather than assuming a GPU throughput.

After reviewing the pilot, start the full run from scratch:

```bash
python -m s2shipnet_stage1_architecture_v2.scripts.train_stage1 --verification "$VERIFY"
```

The trainer requires a successful verification matching the exact code, configuration, manifest, report and GPU software environment. Every execution creates a unique results/stage1_v2/{verification,pilot,full}/timestamp directory. Epoch checkpoints, per-step/epoch losses, environment metadata, source/config/manifest snapshots, completion/failure reports and final encoder weights are preserved. Checkpoints are saved every epoch, so reserve substantial disk space. No best validation checkpoint is selected; final epoch is exported because this stage must not access held-out images. To resume a trusted full-run checkpoint, add --resume <path-to-epoch_NNN.pt>; the continuation uses a new run directory. The exact model, Adam and RNG state are restored. Never load an untrusted checkpoint.

The exported encoder includes the patch projection, raster position embeddings and SAME weights. Stage 2 is not implemented here; transfer into the actual downstream architecture must be separately verified.

## Release notes

Local package validation: Python syntax compilation; two portable data-contract regression tests passed using temporary toy images. Full PyTorch/Mamba GPU tests and actual dataset tests are **not** executed in the package creation environment (PyTorch/Mamba and the actual data are not available there). Run the mandatory verification on your local RTX 5070 Ti.

For GitHub, publish the modular code, documented configuration, audit methodology and permitted result metadata. Do not automatically publish restricted imagery, labels, original absolute paths, raw source manifests or private logs. Keep all unredacted artifacts locally for reproducibility.
