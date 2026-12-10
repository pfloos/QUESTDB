# QUESTDB structured-data migration: working checklist

This is the persistent, ordered task list for the migration. Update the status
and evidence links as each step completes. Tasks are authorized by the project
owner; scientific ambiguities remain explicit until resolved. Spreadsheet
inputs must come from the Git repository, not chat attachments.

## Priorities

- [x] **P1 — Shared molecular schema and notation (completed).** Document the
  target format; make neutral/charged state quantum numbers, transition
  character, charge and geometry context explicit; strengthen validation.
  Preserve original labels and historical IDs; do not infer missing roots.
  Evidence: [schema contract](molecular-json-v2.md), four validated examples,
  19 regression tests and full validation of all 277 molecular documents.
  A before/after comparison preserves every state/transition ID and measurement.
- [x] **P2 — Reproducible, repository-visible molecular JSON (completed).** Generate and
  maintain one molecular file per collection from repository sources, with a
  deterministic importer, a freshness check and documented precedence for
  reviewed corrections. Preserve all original source values and provenance.
  Evidence: [versioned molecular directory](../data/json/README.md),
  277 documents, 602 source-file hashes, independent rebuild comparison,
  stale-file/unmatched-row guards and CI freshness checks.
- [x] **P3 — Website cutover and compatibility.** Explore, Benchmark, state
  details, molecule pages and benchmark packs use the versioned molecular
  data. The build projects compact collection indexes and loads additional
  calculations on demand. The repository utilities read molecular JSON, and
  the website generates flat compatibility downloads. The old repository
  copies are preserved in Git history, indexed by the
  [retirement ledger](../data/audits/retired-json-sources.json).
  Evidence: [website guide](../website/README.md#structured-data-and-properties),
  data-loading tests across all eight collections and matching benchmark
  case IDs, energies, uncertainties and XYZ files across all ten packs.
- [x] **P4 — Consistent labels and energy presentation.** The molecular JSON
  and website present neutral and valence energies to three decimal places
  and core energies to two. The numerical values and machine-readable
  exports retain stored precision. CASPT2 and CASPT3 no-IPEA aliases now share
  method labels, with the original headers preserved. The Properties view
  displays symmetry indices, reported multiplicities, source roots and
  geometry indices according to each dataset's convention.
- [ ] **P5 — Resolve source ambiguities.** Four Pople basis headers were
  resolved as `6-31+G*` (QUEST-Main, Carbon dimer&trimer U3,
  Difluorodiazirine L3 and Furofuran C3, and QUEST-Chrom, Coumarin F3).
  The workbook formulas confirm aug-cc-pVQZ for the HPO, HPS and HSiF
  `TBE/VQZ` cells. Table 3 of the [QUEST#4 paper](https://doi.org/10.1021/acs.jctc.0c00227)
  confirms `6-31+G*` for the CO⁺ `Pop` column and aug-cc-pVTZ for the H₂BO
  and NH₂ `AVT2` columns. The HNC CCSDTQP, nitroxyl CCSDTQ, and naphthalimide
  CCSD headers now resolve to `6-31+G*`. Indacene D3 remains unresolved.
  The [workbook audit](../data/audits/detailed-workbook-import-2026-12-09.md)
  records the basis evidence. The comparison
  report includes nine differences exposed by matching the no-IPEA aliases
  against the curated values. Also review eight valence-reference differences, nine
  charged-label entries, neutral character codes `pis`, `ns` and `ppi/nsp`,
  and the 2021 statistical conventions. Preserve uncertainty when the source
  requires interpretation.
- [ ] **P6 — Multireference information.** Integrate active spaces, state
  averaging, frozen-core choices, IPEA/level shifts and settings variants.
  Complete CuCl/CuH integration beyond the selected cross-checked tables.
- [ ] **P7 — Remaining one-photon/property tables.** The Sarkar CC/TBE blocks
  of S1–S5, S6 energies, S8 and S16 cross-code dipoles, and S18–S22 water
  data are integrated. The Chrayteh main-article calculated tables and
  supplement are archived, with comparison links and flagged CBS source
  differences. Review the group’s CASPT2 calculations in Sarkar S1–S5
  and the two disputed Sarkar S20 strengths. See the
  [one-photon audit](../data/audits/one-photon-review.md) and
  [Chrayteh audit](../data/audits/chrayteh-main-article-review.md).
- [x] **P8 — Corrected two-photon absorption.** The Q-CC3 references,
  corrected Tables S1–S7, and all 25 source geometries are available in
  Properties with the source conventions and exclusion flags. The
  [S8–S10 comparison audit](../data/audits/naim-two-photon-comparison.md)
  records the inferred assignments and the results under conservative
  matching.
- [ ] **P9 — Common property/state integration.** Apply the shared measurement
  model to standalone property datasets. Bind paper-local electronic states to
  canonical QUEST states only with corroborated quantum numbers, energies and
  character. Preserve alternative geometries and source frames explicitly.
  The molecular JSON now links 26 reviewed property records for water,
  diazirine, diazomethane, formaldehyde, and ketene. The remaining records still
  need individual review. See the [one-photon audit](../data/audits/one-photon-review.md).
- [ ] **P10 — Exhaustive coverage inventory.** Account for every source
  table/sheet/observable as imported, deliberately excluded or awaiting
  interpretation; verify state, method, basis, settings and property coverage.
- [ ] **P11 — Final documentation and verification.** Refresh stale descriptions,
  provide neutral/IP/core/DIP/property examples and an update/migration guide,
  check compatibility and complete a visual website review. Automated scientific
  and schema checks run as part of every preceding implementation step.

## Scientific invariants

- Include numerical calculations originating from the Loos and/or Jacquemin
  groups, including their collaborative work. Third-party calculations and
  experimental numbers cited in source papers are bibliography or provenance
  context. The coverage audit records any such values already present so they
  can be reviewed and removed from the benchmark datasets.
- Existing reviewed references, energy values, uncertainties and historical
  state IDs must remain traceable. Metadata changes do not authorize replacing
  conflicting energies.
- Neutral excitation means a charge-conserving transition, including excitation
  of a cation; it does not mean every initial system has zero charge.
- Source array position, repeated-label occurrence and symmetry-root number
  are separate concepts. Unknown quantum numbers remain null.
- Canonical neutral geometries remain preferred. Documented excited structures,
  isomers and conformers retain distinct IDs. A coordinate match is not an
  electronic-state assignment.
- Every measurement records method, basis or explicit unresolved status, units,
  settings where available and a reproducible source locator.
- Source precision and signed properties are preserved separately from display
  precision and explicitly derived magnitudes or component averages.

## Existing completed work and review evidence

The [9 December status report](../data/audits/migration-status-2026-12-09.md)
records the completed imports, counts and remaining interpretations. Detailed
links include the [workbook review](../data/audits/detailed-workbook-import-2026-12-09.md),
[valence review](../data/audits/valence-state-metadata-2026-12-09.md),
[property sources](../data/properties/README.md) and
[2021 statistical conventions](../data/audits/property-statistics-2021-2026-12-09.md).
