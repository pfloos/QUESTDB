# P5 source review

The project owner confirmed on 11 December 2026 that the Indacene D3 CCSD
basis header is a typo for 6-31+G(d). The importer now normalizes that exact
header to 6-31+G*, retaining the original printed label in provenance. See
[the author-confirmation ledger](p5-author-confirmations-2026-12-11.json).

## CASPT2 and CASPT3 without IPEA

[Table 1 of the doubles benchmark](https://doi.org/10.1021/acs.jctc.4c00410)
corroborates three workbook energies and two curated energies at
aug-cc-pVTZ. For cyclopentadienone, the former curated 5.018 eV is the
published IPEA result. The original workbook cells and historical source
locators are retained. The original CNO MRPT DOCX and exact worksheet values establish a shifted historical row assignment across four quartet states. The seven curated multireference methods for each quartet are corrected (28 values). The source labels, active spaces, state averaging, cell locators and former values are recorded in the [correction ledger](p5-cno-multireference-corrections.json). No theoretical best estimate was changed.

| Molecule and state | Method | Historical curated (eV) | Workbook (eV) | Reviewed value (eV) |
| --- | --- | ---: | ---: | ---: |
| Cyclopentadiene singlet A₁ | CASPT2 | 6.130 | 6.249 (`V23`) | 6.249 |
| Cyclopentadiene singlet A₁ | CASPT3 | 6.500 | 6.558 (`X23`) | 6.558 |
| Cyclopentadienone singlet B₁ | CASPT3 | 5.018 | 5.008 (`X20`) | 5.008 |
| Nitrous acid singlet A′ | CASPT2 | 7.970 | 7.978 (`V22`) | 7.970 |
| Nitrous acid singlet A′ | CASPT3 | 7.945 | 7.969 (`X22`) | 7.945 |
| CNO quartet Σ⁺ | CASPT2 | 5.484 | 5.263 (`L28`) | 5.263 |
| CNO quartet Σ⁺ | CASPT3 | 5.756 | 5.766 (`P28`) | 5.766 |
| CNO quartet Σ⁻ | CASPT2 | 5.916 | 7.006 (`L31`) | 7.006 |
| CNO quartet Σ⁻ | CASPT3 | 6.580 | 7.343 (`P31`) | 7.343 |

For CNO, the reviewed values represent the correctly assigned source rows. The ⁴Σ⁻ canonical state is linked to the source π→3s row, second active-space/state-average variant, as corroborated by workbook row 31. The distinct valence Σ⁻ source row is retained independently in the MR archive.

## Neutral and charged labels

The `Carbon dimer&trimer` worksheet identifies `pis` as π → σ in rows 4 and 7 (singlet and triplet Πᵤ), and `ns` as n → σ in row 8
(triplet Σᵤ⁺). The Formamide row 9 workbook label and the original paper
identify π → π* character. The project owner confirmed removal of the additional `nsp` component on
11 December 2026. The canonical state is valence `ppi`; its stable ID and
all excitation energies are unchanged. The master summary metadata agrees.

The [valence audit](valence-state-metadata-2026-12-09.md) records the
eight retained reference differences, the three cleaned C₃ᵥ
configurations, and the six remaining source-label issues. On 12 December
2026 the project owner approved retaining the current repository reference
values and explicit flags for the unresolved labels for v1.4.0.
Original calculations are still needed to resolve their scientific provenance. The unassigned
core-IP output has insufficient provenance for a molecule/site/method
assignment. The [S13 and S17 audit](property-statistics-2021-2026-12-09.md)
documents the source statistical headings, missing EOM-CC3 values and
the separate component and magnitude conventions.
