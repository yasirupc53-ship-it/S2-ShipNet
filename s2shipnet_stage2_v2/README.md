# S²-ShipNet Stage 2 V2 — SGPLG pilot (only)

This incremental package imports, without changing, the existing complete Stage 1 V2 and verified Stage 2 V1 encoder-transfer package. It does **not** implement or train the detector, SSA, decoupling, or confidence head yet. It implements manuscript Section 2.6 (saliency, threshold, morphological opening/closing, connected components, boxes, average saliency confidence), with an explicitly proposed intensity-assisted refinement to improve small-target spatial precision. Confidence is a heuristic score, not a calibrated probability. No manual box is used in generation.

## WSL execution

Place the ZIP in `C:\PythonProjects\S2-ShipNet-Code`, then in the existing CUDA/Mamba virtual environment:

```bash
cd /mnt/c/PythonProjects/S2-ShipNet-Code
unzip -n s2shipnet_stage2_v2_sgplg_pilot.zip
python -m unittest s2shipnet_stage2_v2.tests.test_pilot -v
python -m s2shipnet_stage2_v2.scripts.run_sgplg_pilot generate
```

Run generation only after tests pass (including the OpenCV test, not skipped). The generation command prints the unique run directory. No dataset files are changed. Allow at least 3 GiB free for exact feature/map preservation; the actual run may be substantially smaller. If any gate fails, retain the failure report; do not edit or bypass previous verification artifacts.

After successful generation, run evaluation using the **exact printed generation run directory**:

```bash
python -m s2shipnet_stage2_v2.scripts.run_sgplg_pilot evaluate \
  --generation-run results/stage2_v2/sgplg_pilot/ACTUAL_RUN_ID
```

Replace `ACTUAL_RUN_ID` before execution. Evaluation opens only training label files from the Stage 1 source manifest (must be the corresponding sibling labels directory), checks label geometry and writes a separate versioned evaluation directory. The original manual labels are never overwritten.

## Method and protocol

- Exact verified epoch-300 export (SHA-256 pinned), existing Stage 1 run provenance and Stage 2 V1 transfer-report checks; all 1,604 train-only image hashes rechecked. Existing loader preserves grayscale normalization and bilinear resize to 1024x1024.
- Fixed seed 42 chooses 64 real training images for calibration, 32 different real training images for diagnostic assessment, 32 synthetic training images as a separate diagnostic. They are from the pretraining pool and may share source scenes: this is **not** final independent test performance.
- Encoder runs dense raster tokens, 192x64x64, frozen (no optimizer updates). Feature saliency = average of robust-scaled channel RMS activation and RMS deviation from 5x5 feature-neighborhood mean; bilinear upsample to 1024. Intensity saliency = 0.55 robust-scaled SAR intensity + 0.45 robust-scaled max positive local standardized contrast over 31/81-pixel neighborhoods. The robust scale clips the 50th-to-99.5th percentile interval to [0,1] (range fallback for degenerate percentiles; zero if constant). Inputs are normalized intensity proxies, not calibrated sigma0.
- Compare 12 predefined profiles, including feature-only, intensity-only negative control, 25%/50% feature fusion and small-component refinements. Threshold, morphology, connected region, normalized bounding rectangle, mean component saliency, size filters and NMS. Original coordinate proportions survive the 1024 resize (not aspect-preserving pixel geometry).
- Retain every profile on every selected image. Select a SAME-using profile **only** using real calibration F1 at IoU 0.5, then AP50 and precision for ties; independently compare the best intensity-only control selected on that same calibration subset. Report real/synthetic diagnostic performance only for the selected profile/control. AP50 is 101-point precision-envelope interpolation over pooled score-ordered, one-to-one box matches. This is pseudo-label AP, not detector mAP50.
- No project validation/test images used by this pilot. Do not repeatedly optimize on the same diagnostic subset; any later improvements require a fresh predeclared audit protocol. Training images already have manual labels: pseudo-labels are diagnostic/auxiliary candidates only, not replacements. Later training must preserve true annotations and use genuinely unlabeled training-only images if adding pseudo-labeled examples; otherwise document any alternative auxiliary objective honestly.
- Complete detector mAP50 remains the primary final objective; no guarantee that this pilot or any profile meets manuscript values. Detector training not started. Proceed only after reviewing metrics, false positives and overlays.

## Saved outputs

All new files use `results/stage2_v2/sgplg_pilot/<unique ID>/`: config, exact source snapshot, environment, provenance, selection, exact dense features and component maps (compressed float32 NPZ), all candidates with scores (JSONL), generation report, and any failure. Evaluation creates another unique subfolder with annotation hashes, metrics CSV, full selected predictions, 16 or fewer overlay PNGs (green manual / orange pseudo), evaluation report, and failures. Retain all local results and code; later distribute only authorized assets and selected reproducible GitHub artifacts.

## Verification scope

Creation environment verified Python syntax and portable unit tests. OpenCV, Mamba and CUDA are not available in the creation environment; GPU/saliency tests and actual SAR pilot must pass locally. No synthetic performance numbers are claimed.
