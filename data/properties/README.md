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

## Chrayteh 2021 main article

[`chrayteh-2021-main.json`](chrayteh-2021-main.json) archives the calculated
basis-set series and TBE rows from Tables 1–12 of the
[published article](https://doi.org/10.1021/acs.jctc.0c01111), with the
open [author-hosted PDF](https://pfloos.github.io/WEB_LOOS/pub/95.pdf) as the
transcription source. It includes 1,559 CC results, 100 aug-cc-pVTZ TBEs,
and 99 CBS estimates. The three blank CC cells and the unreported CBS
strength remain null. The archives for Tables 5 and 8 each have two parts,
with source PDF pages and one-based value columns.

The archive preserves source decimal strings, CBS uncertainties, source
state labels, the original coordinates and units, and the distinction
between ground- and excited-state geometries. Its 396 comparison links
identify matching or differing values and pin the source revisions. The
full printed tables are downloadable from Properties. The archive is
independent of benchmark statistics, so overlapping values are never
counted twice.

CBS entries with table/prose disagreements carry both reports and an
explicit status. This applies to both thioformaldehyde A₂ dipoles and the
hydrogen sulfide A₂ dipole uncertainty. Literature and experimental
comparison rows are outside this archive.

## 2021 property benchmark

The primary benchmark tables of [Sarkar et al. (2021)](https://doi.org/10.1021/acs.jctc.0c01228)
are transcribed from the published supplement with original printed precision:

| Dataset | Primary tables | Records |
| --- | --- | ---: |
| `properties-2021-ground-dipoles.json` | S7 and S9 | 16 GS dipoles |
| `properties-2021-excited-dipoles.json` | S14–S15 | 40 ES dipoles |
| `properties-2021-strengths.json` | S10–S12 | 34 oscillator strengths |
| `properties-2021-excitation-energies.json` | S6 | 46 excited states, 552 energies |
| `properties-2021-reference-construction.json` | S1–S5, coupled-cluster, TBE and group CASPT2 blocks | Five molecules, 491 populated cells |
| `properties-2021-geometries.json` | S7.1–S7.18 | 18 source structures |

The primary benchmark calculations use aug-cc-pVTZ as specified by main-article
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
the OU–OR differences from S21 and the two disputed CCSDT values in S20.
Tables S19–S22 are also downloadable from Properties with an explicit review
of the disputed values. See the
[audit](../audits/one-photon-review.md) for the publication decisions.

Select **Excitation energies (Sarkar et al., 2021)** to compare the S6 calculations
against the theoretical best estimates printed in S6. The S1–S5 reference
calculations are downloadable from the Sarkar views. Their CC and TBE blocks
preserve the printed precision, missing cells, and CBS uncertainties.
S2, S4 and S5 include 38 additional CASPT2 values from the group, with IPEA
variants, active spaces, state averaging and a flagged S5 footnote conflict. A
`same_as` entry points to the exact value in a primary table. A `compare_with`
entry preserves the printed alternative and its corresponding primary value.

### Software comparisons

`properties-2021-software-comparisons.json` preserves the signed source values and printed
precision of the cross-code ground-state (S8) and excited-state (S16) dipoles,
including six blank Psi4 cells in S16. Each row points to the corresponding
primary dipole record and source geometry. The two tables are available as a
single JSON download in both 2021 dipole views and as the **2021 cross-code dipole comparisons** dataset. The benchmark statistics
continue to use the primary dipole datasets.

The BH Π EOM-CCSD dipole differs by 0.304 D between CFOUR and Psi4 in S16.
Both printed values are retained, and the S14 benchmark value is unchanged.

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

## Chrayteh 2021 supplement

[`chrayteh-2021-supplement.json`](chrayteh-2021-supplement.json) transcribes
Tables S1–S7 and all geometries in Section S4 of the
[Chrayteh et al. supplement](https://doi.org/10.1021/acs.jctc.0c01111.s001).
It is selectable as **Chrayteh supplementary properties** and available in the source downloads.

| Scope | Populated cells |
| --- | ---: |
| S1, LR and EOM cross-code length-gauge strengths | 120 |
| S2, BH frozen-core and full-correlation comparison | 24 |
| S3–S7, vertical properties at excited-state geometries | 324 |

Table rows and value columns follow the source order. The only blank numeric
cell is the CCSDTQP/6-31+G(d) dipole for formaldehyde's valence state in S5.
The two printed CO strengths of 0.000 in S4 are for a symmetry-allowed
transition and remain in the archive. Signed dipoles retain their source
coordinates and response settings. S3–S7 describe vertical transitions
evaluated at relaxed excited-state geometries. Their geometry labels identify
the optimized structures.

All 13 GS geometries reproduce the Sarkar coordinates exactly. CO and
formaldehyde S1 reproduce the corrected ESA coordinates exactly. All 22
coordinate blocks are preserved in bohr, including the seven other relaxed
geometries. These coordinate links assert geometry equivalence only.

In S1, 23 rows link to the corresponding Sarkar strengths at matching state
and geometry. Across the five program columns, 107 entries equal the
corresponding Sarkar LR or EOM result at printed precision and eight differ
by 0.001. The thioformaldehyde B₂ row remains unlinked because the candidate
Sarkar row is labelled B₁. The archive retains all per-code entries without
adding duplicate values to the primary benchmark statistics.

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

The interactive **Two-photon absorption (Naim et al., corrected)** dataset and source download provide the tables. They do not feed
these values into one-photon statistics or infer state assignments across
methods. For example, the ethylene Rydberg row appears as 1B₁g in the
main tables and 1B₂g in S5 and S7. Both labels remain as printed. The
source's statistical summary tables and figures remain in the supplement.

The [method comparison audit](../audits/naim-two-photon-comparison.md) reconstructs
S8–S10 from the printed source cells. The Properties download contains the
published statistics, the reconstructed values and assignments, and results
under a more conservative matching rule.

The [canonical state crosswalk](../audits/property-state-crosswalk.json)
links 247 reviewed Sarkar, corrected Širůček and FCI-quality source records,
including all 26 FCI states and 15 FCI transitions. Six previously unresolved
records have exact multi-method energy corroboration; printed-label differences
remain explicit. The butadiene 2Bg assignment is unresolved. The
[ESA pair crosswalk](../audits/property-esa-pair-crosswalk.json) records
canonical endpoints for 51 ground-geometry pairs and partial links for two;
relaxed-geometry entries remain separate pending independent state evidence.
The molecular files reference the source records without duplicating their
numerical measurement arrays.

### Interactive source-table views

The Properties selector additionally exposes the corrected Naim two-photon
source tables (including excluded values marked as such, 143 source records)
and Chrayteh main-article basis-set series (50 source records). All original
source tables remain in the downloads. The two-photon view uses direct
same-source-state comparisons to Q-CC3/aug-cc-pVDZ, without guessing uncertain
state assignments or treating individual mixed-state components as statistical
observations. The Chrayteh view includes CBS estimates and uncertainties, and
excludes the three table/prose disagreements from comparison statistics.
Separate XYZ files and geometry ZIPs preserve each study's own structures.

The Chrayteh supplement, cross-code dipole tables (S8 and S16), and reference
construction (S1–S5, including all 38 CASPT2 values) are also interactive as
source-level views. Software, core choices, geometry labels, active-space
footnotes, and conflicting source rows are retained; these views do not
assign an automatic reference or duplicate the primary benchmark statistics.

The 14 selectable property datasets in v1.4.0 use the source-specific conventions above. See the [release notes](../../docs/releases/v1.4.0.md) for unresolved assignments retained without inferred matches.
