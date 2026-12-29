# Final release review / owner checklist

The repository contains a curated historical source snapshot, aggregate experiment records, and documentation. It is not a new experiment or a claim that every driver runs unmodified in a fresh checkout.

## What is included

- Original 142 source/configuration/documentation files, byte-for-byte as recorded in `source_manifest.json`.
- Original 15 aggregate tables and 30 validation-record entries. No numerical results were changed.
- Corrected Grad-CAM source plus the exact locally delivered qualitative driver for Figures 6, 8, 9, 10 and 11 (SHA-256 `61d6ed090472361aadbc113f77420190a11315f050d0a0ffb489425b6fbddbea`).
- Corrected large-scene prediction V2 (SHA-256 `67c1d82c4b1f247a3f34cb4677056d7b0e3a5843761e02999809665f185ee244`), the only full-scene inference driver in the release. Its drawing fix was exercised locally; no earlier exploratory version or output is included.
- The replacement author-supplied Figure 1, `docs/figures/F1.pdf` (SHA-256 `3af3fed78877b835e3cbee49f9276e1deb2a1ebe20e1d68debe9c6e2312b8ba0`) and its aspect-preserving README preview `docs/figures/F1.png` (SHA-256 `d26b176340f6295044e91a5b4cb02df1fb43acc1d02c7e16207e5b6b1c0c68cc`). These are two formats of the same framework illustration and the only permitted binary-figure files. No underlying separate SAR data is distributed.
- Setup instructions, paper citation template, protocol/limitation notes, a source-record audit, a file allowlist checker, and the author-selected AGPL-3.0-only code license.

## What remains local

No separately distributed SAR image files, datasets, raw labels, per-image manifests, checkpoint binaries, per-image predictions, other image-containing figures, scene-review CSVs, earlier large-scene driver versions, or generated large-scene outputs (Figure 12) are included. The author-supplied F1 composite PDF and its PNG preview are the only image exception. Ordinary-image prediction, the published qualitative rendering driver and the corrected large-scene V2 driver are supplied, but outputs remain local. Third-party SAR-NanoShipNet author modules are acquired separately, subject to permission. The existing historical source snapshot includes workstation paths and data-specific references; these are retained for experimental traceability, not as portable configuration or a license to redistribute underlying material. Do not blindly execute historical inventory scripts or download/load untrusted weights.

## Local review before commit

Run in the **release folder**, not the original experiment directory:

```bash
python tools/verify_release_evidence.py --archive-only
python tools/verify_release_evidence.py --project-root /mnt/c/PythonProjects/S2-ShipNet-Code
python tools/check_release_files.py
```

Verify the local qualitative script against the released copy without modifying either:

```bash
cmp generate_s2shipnet_qualitative_v1.py /mnt/c/PythonProjects/S2-ShipNet-Code/generate_s2shipnet_qualitative_v1.py
cmp predict_s2shipnet_large_scene_v2.py /mnt/c/PythonProjects/S2-ShipNet-Code/predict_s2shipnet_large_scene_v2.py
```

The original scripts and aggregate CSVs must not be changed to force a successful audit. If any check fails, stop and investigate; keep all logs and original experiment artifacts. Source references remain frozen even when an earlier attempt failed or a recovery script was needed.

For the V5 update, use the external release finalizer with the exact author-supplied single-page F1 PDF. It verifies the V4 manifest, all historical source and aggregate records, the new preview and the candidate index before staging only these named changes. A working copy can also be staged explicitly after replacing the old documentation image:

```bash
git add -A -- .gitignore README.md docs/REPRODUCIBILITY.md docs/RELEASE_REVIEW.md docs/release_file_manifest.json release_review.json tools/check_release_files.py docs/figures/F-3.webp docs/figures/F1.pdf docs/figures/F1.png
python tools/check_release_files.py --staged
git --no-pager diff --cached --stat
git status --short
```

If all checks pass and the staged list is exactly the intended release changes, commit and push to the existing private repository:

```bash
git commit -m "Refresh author-supplied framework figure and finalize release documentation"
git push origin main
```

The allowlist verifies staged paths and exact contents against the reviewed snapshot, not ownership or security of all code. It intentionally fails on extra tracked files, even if they have a normally allowed extension. It does not sanitize any earlier Git history. Git history must be reviewed separately before a future public release. The manifest is an integrity record, not a digital signature.

## Human approval before public release

- Verify the final journal metadata and report any material changes to the previously accepted results transparently.
- The authors selected AGPL-3.0-only for the original code. Confirm and retain evidence of code ownership, authors' permissions, third-party license compatibility, notices and corresponding-source obligations, including the Ultralytics-dependent extensions and external author modules. The declaration is not an independent compliance audit. Keep private if any obligation or permission remains unresolved.
- Check that Figs. 6–12 in the manuscript correspond to real locally saved outputs from the reported checkpoints. Do not claim independent accuracy for unverified crops or the illustrative large scene.
- Apart from the one explicitly approved composite framework figure, check that restricted data, labels, checkpoints, and image-derived outputs stay local; do not attach them to GitHub Releases, issues, or README. The author's confirmation is specific to the supplied F1 framework and is not an independent review of third-party redistribution rights.
- Disclose actual AI assistance and ensure authors verify the code, interpretation and final paper according to journal requirements.
- Do not claim all benchmarks use identical training budgets, that every detector converged, or that S²-ShipNet wins every metric.
- A syntax/hash audit does not establish runtime correctness, perfect leakage protection, physical scattering fidelity, or licensing compliance. Full GPU reproducibility requires the authorized original data, weights and environment.

V5 does not alter any historical experiment source or aggregate table and does not include the later exploratory check scripts, image predictions, activation maps, or crop annotations. Keep the repository private if code ownership, article permissions or third-party redistribution terms remain unresolved.
