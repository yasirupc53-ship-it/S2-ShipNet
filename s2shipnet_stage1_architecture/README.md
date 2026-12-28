# S²-ShipNet Stage 1 architecture module

This package provides an initial PyTorch implementation of the manuscript's
SGTAM + SAME masked SAR reconstruction pathway.

## Paper-grounded operations
- Eq. (6): patch tokenization
- Eq. (7)-(8): scattering saliency scoring and Top-k token selection
- Eq. (9): Mamba sequence modelling
- Eq. (10): scattering-aware projection
- Eq. (11)-(12): masked-patch reconstruction and MSE objective

## Important reproducibility boundary
The manuscript does not numerically define patch size P, Top-k ratio, the exact
saliency function S(.), Mamba dimensions, or the complete decoder architecture.
The values in `Stage1Config` are explicit provisional implementation choices,
not reported paper hyperparameters. They must be reconciled with supplementary
material or author/code specifications before a definitive experiment or paper
claim.

The implementation intentionally has NO Transformer/CNN fallback. It requires
the actual `mamba-ssm` package and raises an error if it cannot be imported.

## Current state
Architecture source only. No training has been run, no checkpoint is claimed,
and no local project files have been modified by creating this package.
