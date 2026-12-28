# S2-ShipNet E2 v1 — SAME + SSA

Adds SSA to each post-SAME detection head feature (P3, P4, P5), preserving E1's original model and execution. Each block uses additive 1×1, 3×3 and 5×5 convolution branches, dilated context (rate 2), and a learned sigmoid spatial attention map. The 3×3/5×5 branches and context convolution use depthwise-separable operators to limit parameter overhead. A learnable sigmoid mixing gate initially blends 2% of the SSA transformation into the original feature. These are explicit implementation choices; the manuscript figure and equations should reflect them if this variant is selected.

## Verification

From the project root and existing E1 virtual environment:

```
python -m s2shipnet_stage2_e2_v1.scripts.verify_e2
```

Verification reads the original E1 initialization (not the trained epoch-28 checkpoint), preserves every shared tensor, checks zero-gate output parity, and tests AMP gradient flow using a deterministic random image and head-input feature objective. It does not train or evaluate the detector, use labels, or access validation/test images. It does not save a modified model or alter existing experiments. Results are written into a timestamped E2 verification directory.

A dedicated E2 trainer must be added after inspecting E1's trainer and training runner. Do not train E2 by passing its architecture into the unmodified E1 trainer, which may rebuild an E1 model and discard SSA.
