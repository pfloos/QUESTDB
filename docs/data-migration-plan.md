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
  Evidence: [versioned molecular directory](../data/molecular/README.md),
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
- [ ] **P4 — Consistent labels and precision throughout.** Centralize method,
  basis and orbital labels. Apply the agreed neutral-energy display/serialization
  policy consistently across molecular files and exports, retaining original
  precision separately. Keep ADC(2.5) decimal arithmetic checks.
- [ ] **P5 — Resolve source ambiguities.** Review 14 basis headers, 226 energy
  comparisons, eight valence-reference differences and nine charged-label
  entries, plus unresolved neutral character codes `pis`, `ns` and `ppi/nsp`.
  Record each decision, source and reason; preserve uncertainty where
  author interpretation is needed. Review the 2021 statistical conventions.
- [ ] **P6 — Multireference information.** Integrate active spaces, state
  averaging, frozen-core choices, IPEA/level shifts and settings variants.
  Complete CuCl/CuH integration beyond the selected cross-checked tables.
- [ ] **P7 — Remaining one-photon/property tables.** Import the 2021
  reference-construction/software/water basis studies (S1–S6, S8, S16,
  S18–S22) and additional Chrayteh reference-paper data.
- [ ] **P8 — Corrected two-photon absorption.** Verify primary reference values,
  polarization/normalization and units, then import with resonance, assignment,
  combined-state and non-Hermitian sign flags; expose reviewed comparisons.
- [ ] **P9 — Common property/state integration.** Apply the shared measurement
  model to standalone property datasets. Bind paper-local electronic states to
  canonical QUEST states only with corroborated quantum numbers, energies and
  character. Preserve alternative geometries and source frames explicitly.
- [ ] **P10 — Exhaustive coverage inventory.** Account for every source
  table/sheet/observable as imported, deliberately excluded or awaiting
  interpretation; verify state, method, basis, settings and property coverage.
- [ ] **P11 — Final documentation and verification.** Refresh stale descriptions,
  provide neutral/IP/core/DIP/property examples and an update/migration guide,
  check compatibility and complete a visual website review. Automated scientific
  and schema checks run as part of every preceding implementation step.

## Scientific invariants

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
