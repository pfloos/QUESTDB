# Structured-data migration: status on 9 December 2026

Repository XLSX files are the authoritative spreadsheet inputs for this work.
Chat attachments were not used for these assignment corrections. Published
papers and their identified corrected supplements supply additional properties.
Existing curated numerical values take priority over conflicting imports.

The ordered implementation work, including the complete JSON/website migration,
is tracked in the [persistent working checklist](../../docs/data-migration-plan.md).
The shared molecular contract and source-backed examples are in
[the schema guide](../../docs/molecular-json-v2.md).

## Completed

| Area | Result |
| --- | --- |
| State metadata | 23 neutral records corrected against repository subset workbooks; master XLSX metadata and RAD counts reconciled; all 1,534 historical state IDs retained |
| Source headers | Two singlet/triplet block headers corrected with primary-table and numerical corroboration |
| Workbook coverage | 189 worksheets, 173,040 populated cells archived; 1,550 primary rows and 1,857 benchmark rows assigned; zero unmatched rows in either assignment report |
| Structured workbook data | 56,357 measurements/diagnostics; 19,614 additional method/basis calculations exposed in Benchmark and state details |
| Precision | ADC(2.5) recomputed from matching ADC(2)/ADC(3) parents and rounded half-up to three decimals; source precision retained in the workbook archive |
| Corrections | Published dynamic pp-BSE correction and corrected ESA supplement retained with their conventions |
| ESA | All primary corrected tables S1–S38 and S49–S64, four geometry/process scopes, and 30 original structures |
| FCI properties (2023) | 396 dipole measurements, 478 energies/oscillator strengths, 11 source geometries, and 34 HF energies |
| Property benchmark (2021) | 16 GS dipoles, 40 ES dipoles, 34 oscillator strengths; 2,228 source cells (including 3 missing values) plus 1,004 explicitly derived dipole magnitudes |
| Property geometries | 59 source coordinate records verified against canonical structures, preserving source frames and atom order; four missing documented ESA excited structures registered separately; neutral GS defaults retained |
| Valence ionizations | All 58 IP and 42 satellite roots have source state/configuration descriptions; source array roots and electronic symmetry-root numbers remain distinct |
| Core ionizations | All 84 targets have element, 1s character, site, HF orbital index and ambiguity metadata; PBEh starting-point settings and the respective GF2/GW flow parameters are explicit |
| Website | Properties datasets, original XYZ downloads, method/basis calculations, source links, settings-aware comparisons and state descriptions |

## Items requiring interpretation

1. **14 ambiguous basis headers.** The source labels remain intact with a null
   standardized basis and `basis_status: unresolved`. Interpretations requested:
   malformed Pople labels (`6-31+(d)`, `6-31+Gd)`, `6-31+G©`, `6-31+G()`,
   `6-31+G(s)`, `Pop`); `AVT2` in H2BO/NH2; and whether `TBE/VQZ` denotes
   augmented or unaugmented QZ. They are excluded from additional online
   benchmark combinations until resolved.
2. **226 energy comparisons.** Different source values, incomplete radical
   component pairs, differing precision, or differences from curated values
   need source-specific interpretation. All measurements remain in the archive;
   ambiguous added benchmark combinations are withheld. These are review
   candidates, not 226 confirmed numerical mistakes.
3. **Eight valence-reference differences and printed source labels.** No
   reference energies have been overwritten. See the [valence review](valence-state-metadata-2026-12-09.md).
4. **Property statistics conventions.** The 2021 checked source statistics use
   different conventions for norm-based MSE and source-component MAE. Both
   signed components and explicitly derived magnitudes are selectable; website
   metrics consistently use the selected representation. See the
   [statistical audit](property-statistics-2021-2026-12-09.md).

## Remaining import scope

- Additional 2021 reference-construction, software-comparison, and water
  basis-convergence tables S1–S6, S8, S16, S18–S22.
- Additional geometry/property studies in the earlier Chrayteh et al. reference
  paper and supplement, beyond values already represented by the imported
  benchmark tables.
- Corrected two-photon-absorption source: reference conventions, exclusions,
  resonances, and combined-state strengths require a separate checked import.
  It is not currently a selectable website dataset.
- Independent assignment of paper-local property states to canonical QUEST
  excitation states where an energy/character match is needed. A geometry
  match alone is not an electronic-state assignment.

## Verification

Checks cover preserved IDs and corrections, both workbook assignment paths,
ADC(2.5) rounding, published pp-BSE/ESA corrections, property transcription,
gauge/response separation, geometry equivalence and exported XYZ units,
charged target settings, molecular schema, and benchmark/UI data conversion.
Automated Pages builds run these checks on pushes to main. Native visual-browser
inspection was unavailable in this environment; interface checks used JavaScript
integration tests and deployed data/asset requests.

Source and correction details: [workbook audit](detailed-workbook-import-2026-12-09.md),
[property sources](../properties/README.md), [metadata ledger](metadata-corrections-2026-12-09.json).
