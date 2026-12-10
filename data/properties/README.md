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

The ground-geometry ESA data from corrected Tables S19–S38 are imported in
[esa-ground-geometry.json](esa-ground-geometry.json). They cover 53 state pairs
in 22 systems at the ground-state geometries. Each result records its method,
basis, observable, gauge when relevant, unit, printed value, table, and PDF page.
Missing tabulated values are null. State IDs are local to this ESA dataset.
The leading numeral in a printed state label denotes its root within a symmetry.

The imported values retain the corrected supplement's conventions. The website
compares like state pairs at the same geometry and gauge against QR-CC3 with
d-aug-cc-pVTZ. It applies no additional degeneracy factors.

The complete primary data now include the following files.

| File | Scope | Records |
| --- | --- | --- |
| `esa-ground-absorption.json` | Ground-state absorption, S0 geometries, Tables S1–S18 | 71 transitions |
| `esa-ground-geometry.json` | ESA and transition dipoles, S0 geometries, Tables S19–S38 | 53 transitions |
| `esa-relaxed-absorption.json` | Ground-state absorption, optimized S1/S2 geometries, Tables S49–S56 | 16 transitions |
| `esa-relaxed-geometry.json` | ESA, optimized S1/S2 geometries, Tables S57–S64 | 14 transitions |
| `esa-geometries.json` | All original coordinates and optimization levels | 30 structures |

Geometry identity is part of every transition. S1 and S2 refer to different
optimized structures. Table S53 omits the geometry column, so the import uses
the matching molecule and state sequence in S49 and checks that sequence.
Spatial extraction preserves blank numeric cells. Signed strengths and source
precision are retained. The source geometries are stored in bohr and exported
as downloadable XYZ files in angstrom using the CODATA 2018 conversion factor.
The supplement's statistical summary tables provide independent checks.

To regenerate the numerical file from the corrected 134-page PDF, install
PyMuPDF and run the following command. The importer records the PDF SHA-256
and checks the expected row count in each table.

```bash
python -P scripts/import_esa_properties.py /path/to/ct6c00505_si_001.pdf
```

## FCI-quality permanent dipoles and strengths

`fci-2023.json` contains Tables I–XI of
[Damour et al. (2023)](https://doi.org/10.1021/acs.jctc.2c01111), from the
[published supplement](https://doi.org/10.1021/acs.jctc.2c01111.s002).
There are 11 molecules, 26 ground/excited states, 396 dipole measurements, and
478 excitation-energy/oscillator-strength measurements. Dipoles are magnitudes
in Debye. The CC dipoles are orbital-relaxed linear-response values, as described
in the paper. Parenthesized exFCI extrapolation-error estimates are retained
with their source meaning and precision. Comparisons use exFCI at the same
basis. State IDs are local to this source. All 11 original geometries from SI .s001
match the canonical neutral structures within 1e-5 angstrom using element-resolved
interatomic-distance fingerprints (independent of translation, rotation, and
atom order). The original coordinates and 34 HF energies in Hartree are retained
in `fci-geometries.json`; source coordinate frames are preserved in XYZ downloads.
This preserves reproducibility without introducing duplicate canonical structures.

```bash
python -P scripts/import_fci_geometries.py /path/to/ct2c01111_si_001.txt
python -P scripts/import_fci_properties.py /path/to/ct2c01111_si_002.pdf
```

All 30 corrected ESA source structures have verified canonical geometry links.
The four previously absent excited structures (CO S1, glyoxal S1, and silylidene
S1/S2) are registered as documented ES variants with source sections and
optimization levels. The original neutral ground-state geometry remains each
molecule's default. Source-local geometry IDs and original coordinates are
retained alongside the canonical IDs.

## 2021 property benchmark

The primary benchmark tables of [Sarkar et al. (2021)](https://doi.org/10.1021/acs.jctc.0c01228)
are transcribed from the published supplement with original printed precision:

| Dataset | Primary tables | Records |
| --- | --- | ---: |
| `properties-2021-ground-dipoles.json` | S7 and S9 | 16 GS dipoles |
| `properties-2021-excited-dipoles.json` | S14–S15 | 40 ES dipoles |
| `properties-2021-strengths.json` | S10–S12 | 34 oscillator strengths |
| `properties-2021-geometries.json` | S7.1–S7.18 | 18 source structures |

Every calculation has an explicit aug-cc-pVTZ basis, as specified by main-article
Sections 3.1–3.3. The TBE construction includes incremental CCSDTQ corrections.
Orbital relaxation (OR/OU), LR/EOM/ISR formalisms, and gauges remain distinct.
Source dipole signs follow the original coordinate frame; HCF and nitroxyl use
total magnitudes. Magnitudes derived from signed components are separate
observables with an explicit derivation. All 18 original source structures match
the canonical neutral geometries, while downloads preserve source atom order
and coordinate frame.

The website compares each oscillator-strength gauge with the published
length-gauge TBE, explicitly labelled. Dipole errors are computed consistently
for the selected representation. The [statistical audit](../audits/property-statistics-2021-2026-12-09.md)
explains the source's different MSE and MAE conventions for checked methods.
Source-local symmetry occurrences do not assign a canonical QUEST excitation
state without an independent energy/character match.

```bash
python -P scripts/import_properties_2021.py /path/to/ct0c01228_si_001.pdf
```

The website's oscillator-strength and excited-state dipole datasets include
the water basis study from [Table S18](properties-2021-water-s18.json) and
[Tables S19–S22](properties-2021-water-s19-s22.json). The study spans
aug-cc-pVDZ through aug-cc-pV5Z. The publication build joins it to the primary
benchmark and cites the supplementary tables. The source transcription records
the OU–OR differences from S21 and the two disputed CCSDT values in S20. See the
[audit](../audits/one-photon-review.md) for the publication decisions.

## Published oscillator-strength review

The maintained molecular JSON, its download archive, and the website state
details consolidate exact historical/workbook repeats on the same state or
transition, with both source locators. These include 411 oscillator strengths
and 1,151 single-excitation percentages across MAIN, BIO, and CHROM. Values
that differ remain visible.

For the Sarkar and Širůček datasets, the build uses the reviewed
[state matches and exclusions](../audits/one-photon-review.json). Equal tabulated
strengths at matching method, basis, gauge and settings are published once in the
Sarkar dataset with citations to both tables. Strengths reported as zero for
verified electric-dipole-forbidden transitions are omitted from the published
ground-state absorption dataset. The source files in this directory retain the
transcriptions. See the [audit](../audits/one-photon-review.md) for counts and
the additional data available in the supplement.

Reviewed `property_records` links in the molecular JSON identify standalone
paper records by source file, record ID, and geometry. The standalone published
dataset contains the values and the original source citations.

## Two-photon transition strengths

[`naim-2024-two-photon.json`](naim-2024-two-photon.json) archives the
Q-CC3 reference tables (1, 2 and 4) from
[Naim et al.](https://doi.org/10.1021/acs.jctc.4c01090),
Tables S1–S7 from the
[corrected supplement](https://doi.org/10.1021/acs.jctc.6c01763.s001),
and the 25 ground-state geometries from its Section S7. The
[correction](https://doi.org/10.1021/acs.jctc.6c01763) specifies the
TD-DFT velocity gauge and the mixed-state sums for pyridine. Table 1
uses references to Table 2 for 24 repeated aug-cc-pVTZ entries, including
the singles weights. Each row has a source table locator.

The reported observable is the two-photon transition strength δTPA in
atomic units for degenerate, linearly polarized photons, using the
orientation average in Eq. 2 of the article. The archive retains the
printed degenerate-component values and does not apply the article's
experimental comparison factor. It preserves the reported zeros,
non-Hermitian sign exclusions, resonance exclusions, uncertain state
assignments, and state-sum components. Divergent strengths are flagged
explicitly. State-sum metadata lists the component rows and affected
method columns. Table S5 labels its shared energy column CCSD.

The Properties download provides the source tables. It does not feed
these values into one-photon statistics or infer state assignments across
methods. For example, the ethylene Rydberg row appears as 1B₁g in the
main tables and 1B₂g in S5 and S7. Both labels remain as printed. The
source's statistical summary tables and figures remain in the supplement.

The [method comparison audit](../audits/naim-two-photon-comparison.md) reconstructs
S8–S10 from the printed source cells. The Properties download contains the
published statistics, the reconstructed values and assignments, and results
under a more conservative matching rule.
