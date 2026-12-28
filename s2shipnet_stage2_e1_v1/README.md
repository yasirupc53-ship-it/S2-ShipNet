# S²-ShipNet E1 V1 — YOLOv12n + pretrained SAME

This is a **new, versioned E1 ablation implementation**, not the full S²-ShipNet.
It retains the existing official YOLOv12n detector and the exact verified Stage 1
V2 encoder. It contains no SSA, ship-background decoupling, new pseudo labels,
or IoU-quality loss yet. It leaves existing code, checkpoints, and original
image/label files unchanged. Ultralytics may reuse/write its usual dataset cache
files as in E0.

## Architecture

Use the installed Ultralytics 8.4.257 BaseModel._predict_once run_layer
interface. Discover the three real neck feature layer indices and channel
widths from the one-class YOLOv12n detection head (strides 8/16/32), rather than
guessing them. Retain the full original YOLO pathway. A separate, trainable
TransferredSAME encoder receives normalized grayscale SAR intensity, runs the
verified dense 1024x1024 path, and produces Bx192x64x64 features. Grayscale
conversion uses the usual luminance weights on YOLO input; for rectangular
validation batches the normalized spatial coordinates are retained by resizing
the entire image to the fixed encoder grid, and projections are aligned to each
feature map. No raw-image resizing is applied to the original YOLO pathway.

At each selected neck layer, project the dense features with 1x1 convolution
and group normalization, bilinearly align to the target spatial size, and
add a learned gated residual:
    Y_l = X_l + tanh(g_l) * Resize_l(GN_l(Conv_l(SAME(I)))).
The initial gate is 0.02, allowing gradients into the transferred encoder while
largely retaining the original detector. This residual implementation is an
explicit downstream design choice, not a claim of exact reproduction of every
published figure. It can be revised only with a separate version and recorded
results.

The encoder remains FP32 through trainer AMP, validator half conversion, and
checkpoint casting. No CPU substitute or random SAME initialization is permitted.
The original YOLO weights are initialized from the preserved E0 initial weights,
not the trained E0 best checkpoint. The 300-epoch pretrained SAME export and
the existing Stage 1 source, transfer report and data are audited by exact hash.
The selected E0 checkpoint is audited for preservation, not loaded for E1.

## Local execution (WSL, existing project .venv)

Place the ZIP in C:\PythonProjects\S2-ShipNet-Code, then:

    cd /mnt/c/PythonProjects/S2-ShipNet-Code
    unzip -n s2shipnet_stage2_e1_v1.zip
    python -m unittest s2shipnet_stage2_e1_v1.tests.test_portable -v
    python -m s2shipnet_stage2_e1_v1.scripts.run_e1 verify

The verification creates a unique results/stage2_e1_v1/verification/<ID>
directory and records a runtime snapshot, source snapshot, provenance,
data hash audit, layer shapes, parameter counts, exact original YOLO
initialization, exact SAME transfer, zero-gate parity, B=4 AMP diagnostic
forward/backward, gradient norms and rectangular FP16 inference. It opens
no annotation contents, uses only training images for model forwards, and
makes no optimizer updates. Holdout images are hashed for the duplicate audit,
not passed to the model. The diagnostic checks are not detector performance.

Only if the verification PASSES, use its actual printed output directory:

    python -m s2shipnet_stage2_e1_v1.scripts.run_e1 pilot \
      --verification-run results/stage2_e1_v1/verification/ACTUAL_RUN_ID

Replace ACTUAL_RUN_ID with the exact printed ID. The pilot uses the E0
settings (1024, batch 4, seed 42, AdamW lr0=0.001, mosaic/mixup/color jitter
disabled) for five epochs. It checks that all branch parameters are trainable
and present in the framework optimizer before the first update. It uses the
verified training/validation YAML and never evaluates the test set. It uses
the same framework's default training augmentation settings as E0 for
unspecified arguments. All checkpoints are retained; the best epoch is
identified by validation mAP50, not by Ultralytics' default fitness.
A successful pilot is required before preparing full 300-epoch E1 training.

The new run folders are unique and include source snapshots, config, audit
reports, original YOLO weight copy, environment, logs/metrics/plots produced
by Ultralytics, periodic checkpoints, and error reports. Preserve failures too.
Do not change previously verified code or checkpoints in place. No detector
test-set selection or claimed improvement is permitted before independent
evaluation.

## Verification scope

The package was syntax-checked and the three portable tests passed in the
creation environment. PyTorch, Ultralytics, Mamba and CUDA are unavailable
there, so the actual GPU integration and framework training remain unverified
until the local gates pass. The framework's generic GFLOP profiling may not
cover Mamba/custom adapters; report complexity separately after verification.
