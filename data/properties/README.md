# Property source registry

This directory records the sources to use when importing structured
spectroscopic properties. A registered source is not an imported dataset.

## Excited-state absorption (ESA)

Use the [published correction](https://doi.org/10.1021/acs.jctc.6c00505)
and its [corrected supplement](https://doi.org/10.1021/acs.jctc.6c00505.s001)
for the dataset originally published as
[Širůček et al. (2025)](https://doi.org/10.1021/acs.jctc.5c00159).
The preferred file is `ct6c00505_si_001.pdf` from ACS Figshare deposit
31876205.

The correction concerns CO degeneracy conventions and TD(A)-DFT oscillator
strength analyses. It must be considered when importing the data, including
whether a reported strength is an individual component or a sum.
Do not globally multiply all degenerate transitions by the same factor.

The existing QUESTDB JSON does not yet contain a structured ESA collection.
Consequently this update registers the corrected source and updates the
citations; it does not claim that the ESA numerical tables are imported.
The [machine-readable source registry](sources.json) records that status.
