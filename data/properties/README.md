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

The numerical data from corrected Tables S20–S37 are imported in
[esa-ground-geometry.json](esa-ground-geometry.json). They cover 53 state pairs
in 22 systems at the ground-state geometries. Each result records its method,
basis, observable, gauge when relevant, unit, printed value, table, and PDF page.
Missing tabulated values are null. State IDs are local to this ESA dataset.
The leading numeral in a printed state label denotes its root within a symmetry.

The imported values retain the corrected supplement's conventions. The website
compares like state pairs at the same geometry and gauge against QR-CC3 with
d-aug-cc-pVTZ. It applies no additional degeneracy factors.

The excited-state geometry tables and transition-dipole tables remain to be
transcribed. The [source registry](sources.json) records the imported scope.

To regenerate the numerical file from the corrected 134-page PDF, install
PyMuPDF and run the following command. The importer records the PDF SHA-256
and checks the expected row count in each table.

```bash
python -P scripts/import_corrected_esa.py /path/to/ct6c00505_si_001.pdf
```
