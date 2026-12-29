# S²-ShipNet

**Scattering-Guided Self-Supervised Learning for SAR Ship Detection from Large-Scale Unlabeled Data**

Official implementation of S²-ShipNet for SAR ship detection using scattering-guided self-supervised learning.

## Overall framework

![Overall S²-ShipNet framework — scattering-guided SSL and pseudo-label-guided detector refinement](docs/figures/F1.png)

[Download the original framework PDF](docs/figures/F1.pdf).

*Figure 1. Overview of the S²-ShipNet framework.*

S²-ShipNet consists of two stages: scattering-guided self-supervised pretraining using intensity-based saliency (a scattering proxy, not calibrated backscatter), followed by pseudo-label-guided detection refinement with SAME and SSA.

The repository includes model implementations, experimental scripts and reported results. See [Reproducibility](docs/REPRODUCIBILITY.md) for experimental protocols, release scope and limitations.

## Installation

The recorded training environment used Python 3.10.12, PyTorch 2.7.1+cu128, CUDA 12.8, Ultralytics 8.4.257, and an NVIDIA RTX 5070 Ti (16 GB) under Ubuntu/WSL.

Clone the repository and create a dedicated environment (Linux or WSL):

```bash
git clone https://github.com/yasirupc53-ship-it/S2-ShipNet.git
cd S2-ShipNet

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt
```

Check the installation:

```bash
python -m pip check
python -c "import torch, torchvision, ultralytics, mamba_ssm; print(torch.__version__, torchvision.__version__, ultralytics.__version__); print('CUDA available:', torch.cuda.is_available())"
python -m unittest s2shipnet_stage1_architecture_v2.tests.test_data_contract -v
```

The lock file records the original packages; compiled Mamba/CUDA dependencies may require a compatible CUDA toolkit and compiler. Stop if installation, imports or CUDA checks fail. A clean installation on another machine has not been independently verified.

## Data and preparation

No raw SAR images, labels, synthetic image files, per-image manifests, raw predictions, proprietary datasets, pretrained weights or trained checkpoints are distributed. The author-supplied Figure 1 is included as its original PDF and a matching README PNG preview; no other image-containing figures are distributed. Obtain authorized SSTD and SSDD data and the necessary source models independently. See the historical data-build and audit scripts; do not copy test images into training or pretraining.

- SSTD: 676 real labeled training images, 149 real validation images, 147 held-out real test images; 928 synthetic training images. The E3 pseudo-label release adds 190 views (2,195 boxes). Synthetic augmentation uses training sources only. Stage 1 uses image intensity without labels. For SGPLG filter calibration, 64 training-parent photometric views are used with annotations; 192 separate training-parent views form the diagnostic pool. The held-out validation and test images are not used for this calibration.
- SSDD: 800 training, 116 validation, 232 test; 12 training-pool duplicates of official test images excluded. The SSDD proposed model was trained independently, without synthetic SSDD data.
- The historical SSTD main proposed run used self-supervised pretraining and detector training schedules of 300 epochs; the separate SSDD proposed campaign used a 100-epoch schedule. The main SSTD E0 and E3 detectors were trained for 300 epochs; remaining Table 2 comparators were run with a 100-epoch ceiling. Table 5 uses a distinct real-only 100-epoch SSL campaign. Checkpoints were selected using validation mAP50, not test metrics. Other experiments have their own recorded budgets. Early stopping and recovered runs are documented in the drivers and reports.

## Architecture and experiment entry points

| Experiment | Historical script(s) |
|---|---|
| Training-source audit and generation | `audit_*.py`, `generate_s2shipnet_synthetic_v1.py`, `build_s2shipnet_final_dataset_v2.py` |
| SSTD Stage 1 | `prepare_s2shipnet_stage1_pool_trainonly_v2.py`, `s2shipnet_stage1_architecture_v2/scripts/train_stage1.py` |
| SSTD Stage 2 and ablation | `s2shipnet_stage2_v2/`, `s2shipnet_stage2_e1_v1/`, `s2shipnet_stage2_e2_v1/`, `run_s2shipnet_e3_sgplg_v2.py`, `run_s2shipnet_e3_training_v1.py` |
| Table 2 | `run_s2shipnet_table2_v1.py`, `continue_s2shipnet_table2_earlystop_v1.py`, `recover_s2shipnet_table2_v2.py`, `evaluate_s2shipnet_table2_v1.py` |
| Table 3–4 | `evaluate_s2shipnet_tables3_4_v1.py`, `s2shipnet_encoder_comparison_v1/` |
| Table 5 | `run_s2shipnet_table5_v1.py`, `evaluate_s2shipnet_table5_v1.py` |
| Table 6–7 | `run_s2shipnet_table6_v1.py`, `run_s2shipnet_table7_v1.py` |
| Table 8–9 | `analyze_s2shipnet_tables8_9_v2.py` |
| Table 10–11 | `evaluate_s2shipnet_table10_v1.py`, `benchmark_s2shipnet_table11_v1.py` |
| SSDD supplementary comparison | `prepare_ssdd_table_s1_v1.py`, `run_s2shipnet_ssdd_comparison_v1.py`, `run_s2shipnet_ssdd_proposed_v1.py`, `evaluate_s2shipnet_ssdd_table_s1_v1.py` |
| Fig. 7 | `generate_s2shipnet_fig7_v1.py`, `generate_s2shipnet_fig7_gradcam_v1.py`, `generate_s2shipnet_fig7_gradcam_v2.py` |
| Figs. 6, 8, 9, 10, 11 and ordinary-image inference | `generate_s2shipnet_qualitative_v1.py` |
| Illustrative full-scene prediction (Fig. 12) | `predict_s2shipnet_large_scene_v2.py` |

Use the documented CLI entry points and their module READMEs. Do not run historical inspection/audit scripts blindly: some execute immediately and scan the original workstation paths. For example, the Table 6 workflow was preparation, pilot, full training, then independent testing:

```bash
python run_s2shipnet_table6_v1.py prepare
python run_s2shipnet_table6_v1.py pilot --suite PATH_PRINTED_BY_PREPARE
python run_s2shipnet_table6_v1.py full --suite PATH_PRINTED_BY_PREPARE
python run_s2shipnet_table6_v1.py test --suite PATH_PRINTED_BY_PREPARE
```

The provided scripts preserve the original experimental workflows. Follow the module READMEs for data preparation, training, evaluation and inference. Reproduction requires authorized datasets, compatible checkpoints, external dependencies and appropriate local path configuration. See [Reproducibility](docs/REPRODUCIBILITY.md) for execution requirements and limitations.

## How to use

### Training and evaluation

The historical training drivers require the original authorized data, manifests, run artifacts and compatible environment. For a new experiment, adapt paths and artifact references in a separate working copy, record the new protocol, and retain the provenance checks. In the original prepared experiment tree, the following are the principal entry points.

**Stage 1 — self-supervised pretraining.** Prepare the training-only pool as described in the [Stage 1 guide](s2shipnet_stage1_architecture_v2/README.md). Run the GPU/data verification and use the exact report path it prints. Review the separate pilot before starting full training.

```bash
python -m s2shipnet_stage1_architecture_v2.tests.verify_architecture
VERIFY=/path/to/verification_report.json
python -m s2shipnet_stage1_architecture_v2.scripts.train_stage1 --verification "$VERIFY" --pilot-steps 16
python -m s2shipnet_stage1_architecture_v2.scripts.train_stage1 --verification "$VERIFY"
```

**Stage 2 — detector refinement.** The proposed E3 detector uses the transferred SAME encoder, SSA and the approved SGPLG pseudo-label release. See the [E2 implementation](s2shipnet_stage2_e2_v1/README.md), `run_s2shipnet_e3_sgplg_v2.py` and `run_s2shipnet_e3_training_v1.py`. With the original frozen inputs available, run:

```bash
python -u run_s2shipnet_e3_training_v1.py pilot
python -u run_s2shipnet_e3_training_v1.py full --pilot-run /path/to/completed/pilot
```

Use the pilot directory printed by the first command. The E3 historical driver checks the specific approved pseudo-label release and initialization hashes; it is not a generic trainer for arbitrary datasets. The original Table 2 evaluation requires the frozen comparison checkpoints and test data:

```bash
python -u evaluate_s2shipnet_table2_v1.py all
```

These examples reference the archived workflows; the complete run sequence and comparison scripts are listed above.

### Predict a new SAR image with a compatible checkpoint

A trained S²-ShipNet E3 checkpoint is required; model weights are not included. If you have a trusted compatible checkpoint from your own training or authorized access, this example uses the archived model class and the ordinary-image visualization settings (1024 pixels, confidence 0.25). Run it from the repository root in the compatible CUDA environment, replacing both paths.

```python
from pathlib import Path
import torch
from ultralytics import YOLO
from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel

checkpoint = Path("/path/to/trusted_s2shipnet_checkpoint.pt")
image = Path("/path/to/authorized_sar_image.png")

assert checkpoint.is_file() and image.is_file()
assert torch.cuda.is_available(), "A compatible CUDA environment is required"
model = YOLO(str(checkpoint))
assert isinstance(model.model, E2DetectionModel)
assert getattr(model.model, "same_encoder", None) is not None

model.predict(
    source=str(image), imgsz=1024, conf=0.25, iou=0.70,
    max_det=300, device=0, quantize=None, augment=False,
    save=True, project="results/user_inference", name="predict"
)
```

This example is illustrative and has not been GPU-tested on a fresh checkout. Use only trusted serialized checkpoints. It saves local predictions, does not require image labels, and does not establish accuracy or reproduce the paper's test metrics.

### Qualitative figures and ordinary-image prediction

Run these commands from the original, authorized WSL experiment tree with the frozen Table 2 checkpoint and reports, real test data, scene-review manifest, and corrected Fig. 7 Grad-CAM campaign available:

```bash
python -u generate_s2shipnet_qualitative_v1.py overlays
python -u generate_s2shipnet_qualitative_v1.py all
python -u generate_s2shipnet_qualitative_v1.py predict --source /path/to/authorized/image.png
```

`overlays` creates Figs. 6, 8 and 10 from stored predictions; `all` also generates Figs. 9 and 11 with actual gradients. `predict` runs new ordinary-image inference using the frozen proposed detector and checks its checkpoint hash. It does not measure accuracy, and outputs remain local. Qualitative overlays use a display confidence of 0.25 and IoU 0.50 for annotation matching, independently from the AP evaluation protocol. Do not treat custom crops as independently held-out samples without verifying lineage.

### Optional large-scene prediction (Fig. 12)

The corrected, locally exercised `predict_s2shipnet_large_scene_v2.py` is included as an optional illustrative inference driver. Run in the original authorized WSL project with its frozen proposed checkpoint. For large TIFFs, a compatible Rasterio installation is required (the local workflow used the separately installed Rasterio reader). Inspect the file first and run prediction only when inspection reports `ready_for_prediction: true`.

```bash
python -u predict_s2shipnet_large_scene_v2.py inspect --source /path/to/authorized/scene.tif
python -u predict_s2shipnet_large_scene_v2.py predict --source /path/to/authorized/scene.tif
```

The driver scans overlapping 1024-pixel tiles (stride 768), applies ownership filtering and global NMS, and renders overview and illustrative zoom views. V2 fixes drawing-coordinate clipping at zoom boundaries without altering predictions or inference settings. The earlier V1 driver, source SAR imagery, per-scene predictions, generated figures, and results folders are not distributed. Large-scene predictions are not independently verified ship counts or quantitative accuracy results. Source provenance must be verified separately for any independent-test claim.

## Results and scope

`metrics/` contains aggregate values, with separate files for validation and test and provenance in `metrics/provenance.json`. The release builder cross-checks the available main test summary CSVs against the recorded two-decimal console values; other console transcriptions are marked as such. No per-image output is included. Absolute differences between percentage metrics are percentage points. Table 7 is an offline training-pool pseudo-label diagnostic (192 views), not test detection accuracy. Manual training annotations select filter profiles on the separate 64-view calibration set; the diagnostic group is not the independent test set. Table 9 contains 1,008 small, 162 medium and only 5 large test instances. Table 8 has 92 offshore, 23 harbor and 32 dense-clutter test scenes. Complexity values are estimated counted GFLOPs and measured FPS at batch 1, FP32. Table 10 is direct cross-dataset evaluation without target adaptation.

MSFA-YOLO and SAR-NanoShipNet results are independent paper-based reimplementations, not official complete author implementations. SAR-NanoShipNet uses author modules from commit b60291e40fa5902f5064f50d7153a5749a52b018; obtain the source separately with appropriate permission (historical upstream: https://github.com/Z-Yuhao/1). MSFA-YOLO reference DOI: 10.1109/ACCESS.2024.3365777. SAR-NanoShipNet reference DOI: 10.1016/j.isprsjprs.2025.12.006. Review each dependency and code license before publication.

Figure 7 was completed using the corrected Grad-CAM recovery workflow; it is qualitative evidence of activation patterns, not independent verification of physical scattering fidelity. Except for the approved composite architecture figure in this README, image-containing figures are intentionally excluded.

### Selected held-out test results

| Dataset | Model | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
|---|---|---:|---:|---:|---:|---:|
| SSTD | YOLOv12n baseline (E0) | 82.78 | 81.70 | 82.24 | 84.68 | 33.86 |
| SSTD | S²-ShipNet (E3) | 82.44 | 81.14 | 81.79 | 85.50 | 36.24 |
| SSDD | YOLOv12n baseline | 91.37 | 94.69 | 93.00 | 96.93 | 69.91 |
| SSDD | S²-ShipNet | 92.85 | 90.44 | 91.63 | 96.21 | 65.08 |

These are selected held-out results, not a claim of superiority on every metric. See the full [SSTD comparison](metrics/table2_sstd_test.csv) and [SSDD comparison](metrics/table_s1_ssdd_test.csv). Results from Table 5 use a separately trained real-only SSL comparison; they must not be mixed with the Table 2 baseline.

### Complete experimental results (Tables 2–11 and S1)

All values below are rendered from the existing aggregate CSVs, rounded to two decimals for readability. **Bold numeric values** identify the best displayed value in each comparable metric (including ties); bold method names identify the proposed approach. No numerical result or checkpoint was changed. Training budgets and evaluation populations differ across campaigns; comparisons are meaningful within their stated protocols.

#### Table 2 — SSTD held-out detector comparison

| Method | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 73.24 | 78.72 | 75.88 | 76.85 | 33.39 |
| RetinaNet | 78.27 | 74.19 | 76.17 | 78.44 | 33.39 |
| DETR | 72.30 | 69.70 | 70.98 | 66.86 | 21.99 |
| YOLOv8n | 76.79 | **81.87** | 79.25 | 81.91 | 34.77 |
| YOLO11n | 81.05 | 79.35 | 80.19 | 82.33 | 34.78 |
| YOLOv12n | **82.78** | 81.70 | **82.24** | 84.68 | 33.86 |
| RT-DETR-L | 77.50 | 78.30 | 77.90 | 79.25 | 34.92 |
| MSFA-YOLO (reimplementation) | 82.14 | 79.07 | 80.58 | 82.72 | 35.18 |
| SAR-NanoShipNet (reimplementation) | 70.28 | 64.81 | 67.44 | 68.55 | 26.25 |
| **S²-ShipNet (ours)** | 82.44 | 81.14 | 81.79 | **85.50** | **36.24** |

S²-ShipNet reaches the highest mAP50 and mAP50:95 in this comparison. Precision, recall and F1 are not uniformly higher than the alternatives. E0/E3 used 300-epoch budgets; the other models had up to 100 epochs. MSFA-YOLO and SAR-NanoShipNet are paper-based reimplementations.

[Source CSV](metrics/table2_sstd_test.csv)


#### Table 3 — Component ablation (SSTD test)

| Variant | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 — YOLOv12n baseline | 82.78 | **81.70** | **82.24** | 84.68 | 33.86 |
| E1 — SAME fusion | 81.46 | 74.89 | 78.04 | 81.56 | 34.90 |
| E2 — SAME + SSA | **82.88** | 78.64 | 80.70 | 83.86 | 34.08 |
| **E3 — S²-ShipNet** | 82.44 | 81.14 | 81.79 | **85.50** | **36.24** |

E0–E3 are the original ablation checkpoints. Adding modules does not improve every metric monotonically.

[Source CSV](metrics/table3_sstd_test.csv)


<details>
<summary><strong>Table 4 — Encoder comparison (SSTD test)</strong></summary>

| Encoder | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 82.71 | 76.56 | 79.52 | 82.69 | 34.08 |
| ResNet-50 | 77.97 | 75.89 | 76.92 | 80.16 | 33.93 |
| Swin-T | **84.66** | 77.47 | 80.90 | **84.67** | 34.01 |
| SAME (random initialization) | 83.90 | 78.72 | 81.23 | 84.65 | **34.10** |
| SAME + SSL pretraining | 84.10 | **78.89** | **81.42** | 84.42 | 33.74 |

Common gated E1 detector; SSA and SGPLG disabled. The SAME + SSL row uses training-only real and synthetic pretraining; the other encoders are randomly initialized with real-only downstream training.

[Source CSV](metrics/table4_sstd_test.csv)

</details>


<details>
<summary><strong>Table 5 — Self-supervised objectives (SSTD test)</strong></summary>

| Method | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv12n (no SAR SSL) | 77.76 | 73.70 | 75.68 | 80.01 | 34.43 |
| SAME (no SAR SSL) | 79.16 | 77.28 | 78.21 | 81.97 | 33.94 |
| MAE-style | 77.84 | 79.40 | 78.62 | 81.83 | 33.83 |
| SimMIM-style | 79.57 | 76.68 | 78.10 | **83.55** | 34.30 |
| SimCLR-style | **80.40** | 74.02 | 77.08 | 80.66 | 33.55 |
| **Scattering-guided SSL (ours)** | 79.59 | **81.30** | **80.43** | 83.00 | **34.62** |

Separate real-only 100-epoch SSL campaign. MAE, SimMIM and SimCLR are adapted objectives using the common SAME encoder. This YOLOv12n reference is a separate COCO-initialized run with no SAR SSL.

[Source CSV](metrics/table5_sstd_test.csv)

</details>


<details>
<summary><strong>Table 6 — Synthetic detector-training augmentation (SSTD test)</strong></summary>

| Training variant | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real-only detector training | 78.06 | **80.60** | **79.31** | **81.62** | **33.31** |
| Real + synthetic detector training | **81.38** | 75.86 | 78.52 | 80.72 | 32.75 |

Both variants share the locked encoder and original pseudo-label release. The two arms differ in direct inclusion of 928 synthetic detector-training images (866 vs. 1,794 training views). Validation mAP50 increases from 93.05% to 93.41%, but held-out test mAP50 decreases. This is not an ablation of synthetic pretraining.

[Source CSV](metrics/table6_sstd_test.csv)

</details>


<details>
<summary><strong>Table 7 — Pseudo-label quality (training-pool diagnostic)</strong></summary>

| Method | Predictions | TP | FP | FN | Precision (%) | Recall (%) | F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intensity threshold | 2187 | 1903 | 284 | 172 | 87.01 | 91.71 | 89.30 |
| Grad-CAM | 1226 | 1110 | 116 | 965 | **90.54** | 53.49 | 67.25 |
| **SGPLG (ours)** | 2195 | 1911 | 284 | 164 | 87.06 | 92.10 | 89.51 |
| Teacher confidence only | 2201 | 1917 | 284 | 158 | 87.10 | **92.39** | **89.66** |

Evaluated on 192 training-parent diagnostic views, separate from the 64-view filter-calibration subset. One-to-one IoU 0.50 matching; these are not held-out test detection metrics.

[Source CSV](metrics/table7_training_pool_diagnostic.csv)

</details>


<details>
<summary><strong>Table 8 — Scene-wise AP50 (SSTD test)</strong></summary>

| Method | Offshore (%) | Harbor (%) | Dense clutter (%) |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 84.26 | 67.33 | 74.51 |
| YOLO11n | 86.96 | 81.07 | 79.30 |
| RT-DETR-L | 83.53 | 77.03 | 77.06 |
| **S²-ShipNet (ours)** | **87.77** | **91.27** | **81.59** |

92 offshore, 23 harbor and 32 dense-clutter images. COCO-style single-class AP50 with 101-point recall grid.

[Source CSV](metrics/table8_sstd_test.csv)

</details>


<details>
<summary><strong>Table 9 — Ship-size AP50 (SSTD test)</strong></summary>

| Method | Small (%) | Medium (%) | Large (%) |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 74.80 | 86.01 | **100.00** |
| YOLO11n | 80.96 | 88.73 | **100.00** |
| RT-DETR-L | 76.72 | 88.85 | **100.00** |
| **S²-ShipNet (ours)** | **84.46** | **91.79** | **100.00** |

Small: 1,008 instances; medium: 162; large: only 5. The 100% large-ship AP50 values should not be interpreted as robust population estimates.

[Source CSV](metrics/table9_sstd_test.csv)

</details>


<details>
<summary><strong>Table 10 — Cross-dataset generalization</strong></summary>

| Training dataset | Testing dataset | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SSTD | SSDD | 71.62 | 62.45 | 66.72 | 61.59 | 29.67 |
| SSDD | SSTD | 73.78 | 48.34 | 58.41 | 52.92 | 21.53 |

Direct source-to-target testing without fine-tuning or target adaptation. The results demonstrate domain shift, not superiority across different target datasets.

[Source CSV](metrics/table10_cross_dataset_test.csv)

</details>


<details>
<summary><strong>Table 11 — Model complexity and inference speed</strong></summary>

| Method | Params (M) ↓ | Counted GFLOPs ↓ | FPS ↑ |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 41.30 | 421.56 | 26.56 |
| YOLO11n | **2.60** | **16.73** | **144.41** |
| RT-DETR-L | 32.81 | 262.45 | 37.53 |
| SAR-NanoShipNet (reimplementation) | 4.01 | 21.21 | 83.46 |
| **S²-ShipNet (ours)** | 4.92 | 33.94 | 73.39 |

Measured on the recorded RTX 5070 Ti workstation, batch 1, 1024 resolution, FP32. Lower parameters and counted GFLOPs and higher FPS are preferred; GFLOPs are profiler estimates excluding unsupported operators, and FPS excludes disk I/O and offline input preparation.

[Source CSV](metrics/table11_complexity_fp32_batch1.csv)

</details>


<details>
<summary><strong>Table S1 — SSDD held-out detector comparison</strong></summary>

| Method | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 90.27 | 91.77 | 91.01 | 96.62 | 62.96 |
| RetinaNet | 91.37 | 93.59 | 92.47 | 96.62 | 67.79 |
| DETR | 85.14 | 83.52 | 84.32 | 89.65 | 47.95 |
| YOLOv8n | **96.67** | 90.47 | 93.47 | 96.65 | 67.50 |
| YOLO11n | 96.06 | 92.31 | 94.15 | **97.46** | 68.99 |
| YOLOv12n | 91.37 | **94.69** | 93.00 | 96.93 | **69.91** |
| RT-DETR-L | 93.72 | 90.14 | 91.89 | 93.97 | 66.27 |
| MSFA-YOLO (reimplementation) | 96.47 | 92.67 | **94.54** | 97.42 | 66.97 |
| SAR-NanoShipNet (reimplementation) | 77.51 | 79.85 | 78.66 | 73.53 | 41.53 |
| **S²-ShipNet (ours)** | 92.85 | 90.44 | 91.63 | 96.21 | 65.08 |

Separate SSDD training campaign (no synthetic SSDD images); the proposed model does not outperform all alternatives. Dataset and protocol details are documented in the reproducibility notes.

[Source CSV](metrics/table_s1_ssdd_test.csv)

</details>


Validation-only records remain separate in [aggregate metrics](metrics/) and are not mixed into these held-out tables. See [experimental protocols](docs/REPRODUCIBILITY.md) and [metric provenance](metrics/provenance.json) for the original evidence and limitations.

## Citation and license

See `CITATION.md` for the citation template. Publication metadata and licensing must be finalized by the authors before public release. Do not redistribute Ultralytics-dependent or external model source without confirming the applicable permissions and obligations. Keep the repository private until the authors have completed that review.

## Reproducibility Verification

```bash
python tools/verify_release_evidence.py --archive-only
python tools/verify_release_evidence.py --project-root /path/to/original/S2-ShipNet-Code
python tools/check_release_files.py --staged
```

These commands verify the archived code and results, the original experiment reports (if available), and repository file integrity. They do not rerun training or verify redistribution rights. See [Release review](docs/RELEASE_REVIEW.md) for details.
