# S²-ShipNet

Scattering-Guided Self-Supervised Learning for SAR Ship Detection from Large-Scale Unlabeled Data

Research implementation of scattering-aware self-supervised SAR ship detection.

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
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Data and preparation

No SAR images, labels, synthetic images, per-image manifests, raw predictions, image-derived figures, proprietary datasets, pretrained weights or trained checkpoints are distributed in this candidate. Obtain authorized SSTD and SSDD data and the necessary source models independently. See the historical data-build and audit scripts; do not copy test images into training or pretraining.

- SSTD: 676 real labeled training images, 149 real validation images, 147 held-out real test images; 928 synthetic training images. The E3 pseudo-label release adds 190 views (2,195 boxes). Synthetic augmentation uses training sources only.
- SSDD: 800 training, 116 validation, 232 test; 12 training-pool duplicates of official test images excluded. The SSDD proposed model was trained independently, without synthetic SSDD data.
- The historical SSTD main proposed run used self-supervised pretraining and detector training schedules of 300 epochs; the separate SSDD proposed campaign used a 100-epoch schedule. Other experiments have their own recorded budgets and validation checkpoint selection. Early stopping and recovered runs are documented in the drivers and reports.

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

Start with `python SCRIPT.py --help` for the driver-specific arguments. For example, the Table 6 workflow was preparation, pilot, full training, then independent testing:

```bash
python run_s2shipnet_table6_v1.py prepare
python run_s2shipnet_table6_v1.py pilot --suite PATH_PRINTED_BY_PREPARE
python run_s2shipnet_table6_v1.py full --suite PATH_PRINTED_BY_PREPARE
python run_s2shipnet_table6_v1.py test --suite PATH_PRINTED_BY_PREPARE
```

These are historical drivers, **not a turnkey fresh-checkout pipeline**. Some reference frozen run IDs, absolute original workstation paths, external source modules, or checkpoint hashes. Rebuild the required data/artifacts locally or adapt paths in a separate working copy while preserving this source snapshot. Do not bypass provenance checks. See the module README files and original arguments for preparation, training and evaluation. For inference, load the correct architecture and its compatible checkpoint using the corresponding evaluator; do not load an untrusted serialized checkpoint. Full reproduction needs authorized data and artifacts not included here.

## Results and scope

`metrics/` contains aggregate values, with separate files for validation and test and provenance in `metrics/provenance.json`. The release builder cross-checks the available main test summary CSVs against the recorded two-decimal console values; other console transcriptions are marked as such. No per-image output is included. Differences in mAP are percentage points. Table 7 is an offline training-pool pseudo-label diagnostic (192 images), not test detection accuracy. Table 9 contains 1,008 small, 162 medium and only 5 large test instances. Table 8 has 92 offshore, 23 harbor and 32 dense-clutter test scenes. Complexity values are estimated counted GFLOPs and measured FPS at batch 1, FP32. Table 10 is direct cross-dataset evaluation without target adaptation.

MSFA-YOLO and SAR-NanoShipNet results are independent paper-based reimplementations, not official complete author implementations. SAR-NanoShipNet uses author modules from commit b60291e40fa5902f5064f50d7153a5749a52b018; obtain the source separately with appropriate permission (historical upstream: https://github.com/Z-Yuhao/1). MSFA-YOLO reference DOI: 10.1109/ACCESS.2024.3365777. SAR-NanoShipNet reference DOI: 10.1016/j.isprsjprs.2025.12.006. Review each dependency and code license before publication.

Figure 7 was completed using the corrected Grad-CAM recovery workflow; it is qualitative evidence of activation patterns, not independent verification of physical scattering fidelity. Image-containing figures are intentionally excluded.

## Citation and license

See `CITATION.md` for the citation template. Publication metadata and licensing must be finalized by the authors before public release.
