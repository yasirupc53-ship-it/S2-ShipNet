# S²-ShipNet Stage 2 V1 — transfer foundation

This package implements the first downstream gate only: exact transfer of the
completed Stage 1 V2 encoder. It does not contain SGPLG, the YOLOv12n-based
detector, SSA, ship–background decoupling, fusion, or the confidence-aware head
yet. These will be separate verified modules, not silently substituted models.

## Architecture and protocol

Reuse all 51 exported tensors (1,880,832 trainable parameters): patch embedding,
learned raster position, and four real Mamba layers with their projection. Use
the existing Stage 1 V2 implementation without changes. The Stage 1 decoder is
not part of the downstream encoder. The dense path runs all 4,096 patches in
raster order at 1024×1024 input and emits [B,192,64,64]; this is a documented
downstream design choice, not the masked Stage 1 training procedure. Masked
feature parity is checked separately before dense processing.

The gate checks the exact SHA-256 of the user's trusted locally generated
encoder and full epoch-300 checkpoint, Stage 1 configuration/code/data
fingerprints and snapshots, the completed 300-epoch log, all 1,604 training
image hashes and paths, exact exported-weight identity, masked feature parity
with Stage 1, finite dense features, and gradient flow on one real and one
synthetic training image. It performs zero optimizer updates and checks that
the copied weights did not change; it does not read annotation files or access
validation/test images. A diagnostic gradient is not a detection training run.

## Run locally

Extract the ZIP next to the existing Stage 1 package in S2-ShipNet-Code. Keep
the existing Stage 1 installation and WSL CUDA environment. Do not overwrite it.

```bash
cd /mnt/c/PythonProjects/S2-ShipNet-Code
unzip -n s2shipnet_stage2_v1_transfer.zip

python -m s2shipnet_stage2_v1.tests.verify_transfer \
  --stage1-run results/stage1_v2/full/20261225T102914Z_e98aef48 \
  --encoder-sha256 d796efda7119e2b402f0ead46e6656433177efcb5e033eb1392a0a8fc23ea68a \
  --checkpoint-sha256 6177eb5c7b23273ee24c741c844ae83baf246054bf98ae0c41a9da93bcc7f9a5
```

All new reports are written to a unique results/stage2_v1/transfer_verification
directory. No original source files, datasets, or Stage 1 checkpoints are
modified. If any check fails, keep its failure report and investigate before
proceeding. A pass only verifies transfer and feature/gradient contracts;
it does not establish pseudo-label quality or detection accuracy.

## Publication

Keep the full local audit history and original artifacts. Later publish only
the agreed final source, architecture, configurations, reproducibility
instructions, and dataset files whose redistribution is authorized. Do not
publish private absolute paths or restricted data.

Creation-environment testing: Python syntax and portable log checks only.
PyTorch, Mamba, the real images and CUDA are not available in the package
creation environment. The user's GPU transfer check is mandatory.
