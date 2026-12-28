# S²-ShipNet

**Scattering-Guided Self-Supervised Learning for SAR Ship Detection from Large-Scale Unlabeled Data**

Research implementation of scattering-aware self-supervised SAR ship detection. This repository is a reviewed research archive and release candidate, not a guarantee of a complete runnable fresh checkout. See [release review](docs/RELEASE_REVIEW.md) before changing repository visibility.

## Overall framework

![Overall S²-ShipNet framework — scattering-guided SSL and pseudo-label-guided detector refinement](docs/figures/F-3.webp)

*Figure 1. Overall two-stage S²-ShipNet architecture (author-supplied framework illustration). The SAR example panels illustrate the workflow; they are not independent quantitative evaluation results. The labels “unlabeled” describe training images with annotations withheld during SSL, and “simulated” refers to synthetic SAR augmentation/injection rather than a calibrated physical simulation.*

<details>
<summary>Data-free schematic of the workflow</summary>


```mermaid
flowchart TB
    subgraph S1["Stage 1 — Scattering-guided self-supervised pretraining"]
      direction LR
      A["Real and synthetic SAR<br/>training images"] --> B["SGTAM<br/>Intensity-guided Top-k masking"]
      B --> C["Visible patch tokens<br/>and positional embeddings"]
      C --> D["SAME<br/>Mamba encoder"]
      D --> E["Masked-patch reconstruction"]
      B -. "Original masked intensities" .-> F["Masked-patch MSE"]
      E --> F
    end
    D --> W["Transfer pretrained SAME weights"]
    subgraph S2["Stage 2 — Pseudo-label-guided detection refinement"]
      direction TB
      G["Manually annotated SAR<br/>training set"] --> H["E2 teacher<br/>YOLOv12n + SAME + SSA"]
      G --> I["Photometric views<br/>from real training parents"]
      H --> J["Teacher-assisted SGPLG"]
      I --> J
      J --> K["Confidence and<br/>region-support filtering"]
      K --> L["Accepted pseudo-labels"]
      G --> M["Combined manual and<br/>pseudo-supervised training set"]
      L --> M
      N["SAR input<br/>1024 × 1024"] --> O["YOLOv12n backbone"]
      N --> P["Transferred SAME"]
      O --> Q["Gated multi-scale fusion<br/>P3 / P4 / P5"]
      P --> Q
      Q --> R["Residual SSA<br/>P3 / P4 / P5"]
      R --> T["Anchor-free head<br/>Class and box regression"]
      M -. "Detector supervision" .-> T
      T --> U["Decode and NMS"]
      U --> V["Ship detections"]
    end
    W --> H
    W --> P
    classDef input fill:#e6f1fc,stroke:#7598bc,color:#1b3048
    classDef encoder fill:#fff3d3,stroke:#b99856,color:#3d2d16
    classDef transfer fill:#eee4f7,stroke:#a28abb,color:#37274d
    classDef filter fill:#e5f1e4,stroke:#789a75,color:#244628
    class A,G,I,N input
    class B,C,D,E,F,H,O encoder
    class W,J,P,Q transfer
    class K,L,M,R,T,U,V filter
```

</details>

The SGTAM saliency is a fixed intensity-based scattering proxy, not a calibrated physical backscatter estimate. Stage 1 learns features by predicting masked intensities; Stage 2 introduces teacher-assisted pseudo-labels and gated multi-scale SAME/SSA detector refinement.

See [reproducibility and experimental scope](docs/REPRODUCIBILITY.md) for the comparison protocols, limitations and local evidence audit.

This release preserves the versioned experimental drivers and architecture modules, including historical recovery scripts. It separates held-out test measurements, validation measurements, and the training-pool pseudo-label diagnostic.

## Environment

Recorded workstation: Windows 11 + WSL, NVIDIA GeForce RTX 5070 Ti (16 GB); Python 3.10.12, PyTorch 2.7.1+cu128, CUDA 12.8, Ultralytics 8.4.257. The dependency snapshot is captured from the local active environment by the release builder. Use a dedicated environment; installation of CUDA wheels depends on OS and driver compatibility.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt
```

Requirements may need platform-specific adjustment. The lock file excludes direct/private package URLs and CUDA-specific torch wheels. Check CUDA before training.

```bash
python -m pip check
python -c "import torch, torchvision, ultralytics, mamba_ssm; print(torch.__version__, torchvision.__version__, ultralytics.__version__, torch.cuda.is_available())"
```

## Data and preparation

No raw SAR images, labels, synthetic image files, per-image manifests, raw predictions, proprietary datasets, pretrained weights or trained checkpoints are distributed. The single author-supplied composite framework figure is included with the author's confirmation; no other image-containing figures are distributed. Obtain authorized SSTD and SSDD data and the necessary source models independently. See the historical data-build and audit scripts; do not copy test images into training or pretraining.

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

These are historical drivers, **not a turnkey fresh-checkout pipeline**. Some reference frozen run IDs, absolute original workstation paths, external source modules, or checkpoint hashes. Rebuild the required data/artifacts locally or adapt paths in a separate working copy while preserving this source snapshot. Do not bypass provenance checks. See the module README files and original arguments for preparation, training and evaluation. For inference, load the correct architecture and its compatible checkpoint using the corresponding evaluator; do not load an untrusted serialized checkpoint. Full reproduction needs authorized data and artifacts not included here.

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

## Citation and license

See `CITATION.md` for the citation template. Publication metadata and licensing must be finalized by the authors before public release. Do not redistribute Ultralytics-dependent or external model source without confirming the applicable permissions and obligations. Keep the repository private until the authors have completed that review.

## Verify before publishing

```bash
python tools/verify_release_evidence.py --archive-only
python tools/verify_release_evidence.py --project-root /path/to/original/S2-ShipNet-Code
python tools/check_release_files.py --staged
```

The first command checks historical bytes and the released numerical records; the second checks the original experiment reports locally. The third checks all tracked/staged Git paths and bytes against the reviewed release manifest. The checks do not rerun training or establish release rights. See [release review](docs/RELEASE_REVIEW.md) for Git staging instructions and limitations.
