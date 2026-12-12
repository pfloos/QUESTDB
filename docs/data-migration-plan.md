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
- [x] **P5 — Source review and conservative release disposition.** The [P5 audit](../data/audits/p5-source-review.md)
  records the published resolution of five no-IPEA differences, the review
  of all 52 rows in the 2021 S13/S17 statistical tables, and the resolved
  carbon-dimer character codes and C₃ᵥ configuration labels. The
  author-confirmed Indacene D3 basis and Formamide character edits are now
  implemented (see the [confirmation ledger](../data/audits/p5-author-confirmations-2026-12-11.json)).
  On 12 December 2026 the project owner approved retaining the repository
  reference values and explicitly flagging unresolved assignments for v1.4.0.
  Original records are still needed to resolve the scientific provenance of
  eight valence-reference differences, six printed charged-state label
  issues, and the unassigned core-IP output. See the
  [valence audit](../data/audits/valence-state-metadata-2026-12-09.md). The original CNO DOCX and
  worksheet corroborate corrections to 28 historical quartet MR energies.
- [x] **P6 — Multireference information.** Publish 88 group source tables
  with active spaces, state averaging, frozen-core choices, IPEA variants, and
  explicit level-shift footnotes. Link all 132 CuCl/CuH energies to their 15
  QUESTDB transitions at aug-cc-pVDZ and aug-cc-pVTZ, with per-calculation
  settings in the molecular JSON. The [crosswalk](../data/audits/multireference-crosswalk.json)
  now links 574/586 source rows (4,111/4,206 numerical variants). The remaining
  12 rows are archived without inferred assignments. Linked source-only variants
  appear separately in state details and never replace primary benchmark values.
- [x] **P7 — Remaining one-photon/property tables.** The Sarkar CC/TBE blocks
  of S1–S5, S6 energies, S8 and S16 cross-code dipoles, and S18–S22 water
  data are integrated. The Chrayteh main-article calculated tables and
  supplement are archived, with comparison links and flagged CBS source
  differences. The 38 group CASPT2 values from S2, S4 and S5 are archived
  with their settings. The S5 footnote e symmetry discrepancy remains
  flagged. Both S20 LR-CCSDT/aug-cc-pV5Z strengths reproduce the published
  mean errors, and are downloadable with the source conflict and an
  exclusion from primary comparisons pending confirmation. See the
  [one-photon audit](../data/audits/one-photon-review.md) and
  [Chrayteh audit](../data/audits/chrayteh-main-article-review.md).
- [x] **P8 — Corrected two-photon absorption.** The Q-CC3 references,
  corrected Tables S1–S7, and all 25 source geometries are available in
  Properties with the source conventions and exclusion flags. The
  [S8–S10 comparison audit](../data/audits/naim-two-photon-comparison.md)
  records the inferred assignments and the results under conservative
  matching.
- [x] **P9 — Common property/state integration with conservative matching.** Apply the shared measurement
  model to standalone property datasets. Bind paper-local electronic states to
  canonical QUEST states only with corroborated quantum numbers, energies and
  character. Preserve alternative geometries and source frames explicitly.
  The molecular JSON now links 247 reviewed Sarkar, corrected Širůček and FCI-quality records. Six
  previously unresolved links are corroborated by exact multi-method energies;
  the butadiene 2Bg assignment remains unresolved. Fifty-one of 53 ground-geometry
  ESA pairs have both endpoints independently linked, two have partial links.
  Relaxed-geometry records retain separate source identities pending independent
  corroboration. This conservative disposition was accepted for v1.4.0;
  these outstanding scientific assignments are not claimed as resolved.
  See the [ESA pair crosswalk](../data/audits/property-esa-pair-crosswalk.json). See the
  [state crosswalk](../data/audits/property-state-crosswalk.json) and the
  [one-photon audit](../data/audits/one-photon-review.md).
- [x] **P9a — State-centric molecular JSON v3.** Switch all maintained
  neutral and charged molecular files to nested state blocks, grouped
  energy/property calculations, and shared provenance and settings. The
  website and repository utilities read v3; the old molecular ZIP and examples
  are retired. Exact normalization and freshness checks preserve source
  identities and values. See the [v3 contract and examples](molecular-json-v3.md).
- [x] **P10 — Repository coverage inventory.** The deterministic
  [coverage report](../data/audits/coverage-inventory.md) and
  [machine-readable inventory](../data/audits/coverage-inventory.json) account
  for committed workbooks, cells, molecular records, website projections,
  property source tables, source registries and multireference tables.
  CI checks inventory freshness.
- [x] **P10b — Follow-up coverage implementation.** Resolve the explicit review queues:
  unprojected finite energies, assigned-row numeric cells without molecular
  source locators, master-workbook differences, property selector collisions,
  and untranscribed external table scope. The 31 master-workbook discrepancies
  have been reconciled without altering the original subset sources; see the
  [correction ledger](../data/audits/p10b-master-corrections.json). Explicit
  SCF/ROHF totals and workbook diagnostics are inventoried separately.
  Twelve inline CCSDT-3 cells on six CT states are linked (six new method/basis
  measurements, six corroborating existing values). The ethylene genuine
  double's three CIPSI basis assignments and benzoquinone PC-NEVPT2/AVTZ
  source are verified against [Table 1 of the 2024 doubles paper](https://doi.org/10.1021/acs.jctc.4c00410).
  Multireference integration now links 4,111 of 4,206 source variants; the
  remaining 95 variants on 12 rows lack adequate state corroboration and
  remain scientific review items, not missing source data.
  The fixed historical 824-state pool and 50-state diet have been refreshed
  from current MAIN molecular records by stable state IDs; seven distinct
  corrected references and other changed fields are recorded in the
  [diet crosswalk](../data/audits/diet-membership-crosswalk.json). No new
  genetic optimization or membership change was made.
  The corrected Naim two-photon archive and Chrayteh basis-set series are
  selectable in Properties, with source geometries and exclusion flags. The
  supplementary code comparisons and reference-construction tables are
  also selectable as source-level data without pooled benchmark statistics.
  No assigned-row workbook cells remain unclassified; the cyclopropene Y5
  reported spatial-extent difference (5 versus 6 from the displayed rounded
  values) remains flagged without changing the source.
  The source-study inventory does not
  assert that publications beyond the registered sources have been exhausted.
- [x] **P11 — Final documentation and verification.** Refresh stale descriptions,
  provide neutral/IP/core/DIP/property examples and an update/migration guide,
  check compatibility and complete a visual website review. The
  [maintenance guide](data-maintenance.md) and six small v3 examples now cover
  the data maintenance workflow. The 11 December 2026 deployment was verified
  at `f59f3ea`: Explore and detailed state tables, Benchmark (including all
  67 transition-metal CC3/aug-cc-pVDZ and aug-cc-pVTZ states), Properties,
  Gaussian/Lorentzian spectra, geometry viewer and downloads. All 51 Python
  regression tests, JavaScript checks and the production build/deployment
  passed. The v1.4.0 release includes the approved source-review limitations.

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
