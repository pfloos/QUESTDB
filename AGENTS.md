# AGENTS.md

Working notes for AI coding agents and for anyone adding data. `README.md`
explains QUESTDB to users and `docs/` holds the format contracts. This file
says where the data lives, what is generated, how to add an entry, and how to
verify a change before pushing.

## What the repository is

A benchmark database of vertical excitation energies (eV), oscillator
strengths, dipoles and ionization potentials, plus a static explorer built
from the same checkout.

| Collection  | Directory              | Files | Transitions |
| ----------- | ---------------------- | ----: | ----------: |
| MAIN        | `data/json/MAIN`       |   117 |         927 |
| RAD         | `data/json/RAD`        |    33 |         281 |
| CHROM       | `data/json/CHROM`      |    22 |         203 |
| BIO         | `data/json/BIO`        |     5 |          56 |
| TM          | `data/json/TM`         |    11 |          67 |
| valence_IPs | `charged/valence_IPs`  |    23 |         100 |
| core_IPs    | `charged/core_IPs`     |    43 |          84 |
| DIPs        | `charged/DIPs`         |    23 |          46 |

277 documents, 1534 neutral transitions and 230 charged reference
transitions (counts from `data/json/manifest.json`, commit `9220016`).
Neutral references are TBE at aug-cc-pVTZ by default, with a separate
aug-cc-pVQZ value where reported. Charged references are sCI, at
aug-cc-pCVTZ for core ionizations.

The site is published from `main` on every push
(`.github/workflows/questdb-pages.yml`), so a merge is a release.

## Invariants the build enforces

Read `website/validation.py`, `website/build.py` (geometry registry) and
`scripts/update_molecular_json.py` before touching data. The short list:

1. Files on disk are v3 (`schema_version: 3`, `schema_revision: 0`).
   Validation, tabular utilities and the site work on the normalized v2
   record produced by `molecular_v3.to_v2`, checked against
   `data/schema/molecule-v2.schema.json`. Both schemas must hold, and the v3
   document must survive an exact v3 to v2 to v3 round trip.
2. The path must be `data/json/<COLL>/<molecule_id>.json` or
   `charged/<COLL>/<molecule_id>.json`, with `molecule_id` equal to the
   filename stem and `collection` equal to the directory name.
3. Every document has a local `gs` state whose charge equals
   `reference_charge`. Charge change per process: +1 for
   `valence_ionization`, `satellite_ionization`, `core_ionization`; +2 for
   `double_ionization`; 0 otherwise.
4. `printed_value` must equal `value` rounded half-up to three decimals, or
   two for `core_IPs`; `validate_molecule` recomputes it and rejects a
   mismatch. ADC(2.5) is the arithmetic mean of the ADC(2) and ADC(3) values
   at the same basis, then rounded.
5. `position` on a transition is a document-wide 0-based sequence with no gap
   and no duplicate. It restores the original v2 array order.
6. State and transition IDs are stable strings. Keep the existing ID when
   editing an entry. `data/state-id-aliases.json` maps IDs derived from
   corrected labels back to the historical ones.
7. Every XYZ under `geometries/xyz`, `charged/valence_IPs/geometries` and
   `charged/core_IPs/geometries` must be registered in
   `geometries/registry.json`, and every registry entry must have its file.
   One default geometry per species, unique paths, explicit `charge` on
   ionic species.
8. Every `source.path` in a molecular document must name a file present in
   the repository, or a path listed with its checksum in
   `data/audits/retired-json-sources.json`.
9. Nothing is inferred. Unreported numbers stay `null`. A basis label the
   importer cannot parse is stored with `basis_status: "unresolved"` and
   `basis_source_label`. A conflict is recorded under `data/audits/` and left
   visible in the data.

## Curated versus generated

| Path | Kind | Notes |
| ---- | ---- | ----- |
| `data/json/<COLL>/*.json`, `charged/<COLL>/*.json` | curated | Source of truth, authored |
| `data/xlsx/QUEST-*.xlsx` | curated | Six workbooks, primary tables |
| `data/properties/*.json` | curated | Transcribed paper tables |
| `data/cas/*`, `geometries/registry.json`, `geometries/xyz/*` | curated | Active spaces, structures |
| `data/json/manifest.json` | generated | Counts, file and source hashes |
| `docs/examples/*.json` | generated | Four validated schema examples |
| `data/audits/coverage-inventory.*` | generated | Deterministic inventory |
| `site/` | generated | Build output, gitignored |

Inside a molecular document, a measurement whose `source.path` starts with
`data/xlsx/` is a linked workbook row. The build drops those measurements and
re-imports them from the workbook on every run, so editing one in JSON is
lost. Change the workbook cell instead. Every other measurement is curated
and wins over a workbook row at the same method and basis.

The same rule decides where a correction goes: edit the molecular record for
a reviewed reference, edit the XLSX for a workbook cell, and keep the two
consistent (the TBE/AVTZ value is the anchor that binds a workbook row to a
curated state).

Any edit to a workbook, a property file or a registered geometry also changes
the source hashes stored in `data/json/manifest.json`, so run `--write` after
it even when no molecular document changed by hand.

## Adding data

### New geometry

1. Write `geometries/xyz/<id>.xyz` in angstrom (atom count, comment line,
   `element x y z`).
2. Add a registry entry:
   `"<id>": {"species": "<species>", "xyz": "geometries/xyz/<file>.xyz", "texLine": 1234}`.
   Use `variant` for a second structure of the same species and exactly one
   `"default": true` per species. Add `"charge": 1` for an ion.
3. For a neutral structure that belongs to the publication source, add the
   coordinate block to `geometries/TeX/QUEST-geometries.tex` and regenerate
   the XYZ with `scripts/txt2xyz.py`; `texLine` points at that block.
4. For a charged benchmark, keep the exact input file under
   `charged/<COLL>/geometries/` and add a `chargedBenchmarks` entry mapping
   the historical source path to `{"geometryId": ..., "benchmarkXyz": ...}`.
   `build.py` compares that map with the molecular records in both
   directions.

New species are keyed by the registry `species` field, so two isomers need
two distinct species values.

### New state or transition in an existing molecule

1. Add the row to the molecule's sheet in `data/xlsx/QUEST-<set>.xlsx`, inside
   the primary table below `TBE Search` (the importer reads that block to
   assign states; later `METHOD/BASIS` blocks only attach method columns).
   Put the multiplicity in the column left of the state label and fill the
   `TBE/AVTZ` cell. That cell is the anchor: a row without a reference
   energy is reported as `Missing reference energy` and blocks the refresh.
2. Add the state and the transition to the molecular document. A vertical
   excitation is nested under its final state; a fluorescence transition is
   nested under its initial state and goes from the excited state to `gs`.
3. Run the verification loop below.

Minimal new state (v3 nesting):

```json
{
  "id": "<state-id>",
  "label": "^1B_1",
  "charge": 0,
  "multiplicity": 1,
  "character": "valence",
  "geometry_id": "<geometry-id>",
  "spatial_symmetry": {"symbol": "B", "index": 1, "inversion": null, "reflection": null, "primes": 0},
  "symmetry_root": null,
  "properties": {},
  "transitions": [
    {
      "id": "<transition-id>",
      "from": "gs",
      "to": "<state-id>",
      "position": 0,
      "process": "vertical_excitation",
      "geometry_id": "<geometry-id>",
      "orbital_character": {
        "source_code": "npi",
        "status": "assigned",
        "kind": "orbital_transition",
        "components": [{"initial_orbitals": ["n"], "final_orbitals": ["pi*"]}]
      },
      "energies": {
        "unit": "eV",
        "references": [
          {"value": 4.5, "method": "TBE", "basis": "aug-cc-pVTZ", "printed_value": "4.500",
           "construction": "exFCI/AVTZ", "safe": true, "sources": [{"position": 0, "source": "source1"}]}
        ],
        "calculations": []
      },
      "properties": {}
    }
  ]
}
```

Field rules behind that skeleton:

- A state and its vertical transition often share the same ID. Any unique
  stable string is accepted; keep the old one when editing.
- `label` is the compact LaTeX term (`^1B_1`, `^3\Sigma_u^-`, `2 ^2B_1`).
  `validate_molecule` recomputes it from `spatial_symmetry` and
  `multiplicity` with `notation.state_notation`, so an inconsistent pair is
  rejected. A source occurrence or array root is never a `symmetry_root`.
- `character` is `valence`, `rydberg` or `mixed` and drives the V/R column.
  `orbital_character.source_code` keeps the legacy code (`ppi`, `npi`, `n3s`,
  `dou`, `n.d.`); `notation.transition_character` maps the known ones and
  marks anything else `unresolved`.
- `energies.references` holds `TBE` (or `sCI` for charged collections);
  `energies.calculations` holds the method results.
- `properties` is keyed by observable: `oscillator_strength` (unit `"1"`),
  `single_excitation_percent` (unit `"%"`), `spatial_extent`, `spin_squared`,
  `orbital_assignment`, `source_diagnostic`.
- `sources` must be non-empty. Each entry points to a `source_registry`
  locator; a locator is a context (path, sheet, state ID) plus cell or field
  details. Copy the pattern of a neighbouring state.

### New neutral molecule

1. Geometry and registry entry (above).
2. New sheet in the right workbook, titled with a molecule alias (the species
   id, the display name, the formula, a geometry id, or an existing label;
   matching is NFKC, casefold, and ignores spaces, `_`, `{`, `}`), with the
   primary table layout and a `TBE/AVTZ` value for every state.
3. New molecular document, copied from the closest existing file. Keep
   `collection`, `molecule_id`, `name`, `formula`, `reference_charge`,
   `geometries`, `states`, `calculation_settings`, `source_registry` and
   `source_schema`.
4. If the display name or formula differs from the species id and the XYZ
   element counts, add an entry to `NAMES` or `DISPLAY_FORMULAS` in
   `website/catalog.py`.
5. Run the verification loop. The refresh refuses to finish until every
   neutral transition has exactly one matched workbook row, so a missing or
   ambiguous sheet stops it. Sheets that match no molecule are listed under
   `unmatched_sheets` in `site/data/workbook-reconciliation.json`.

For an unpublished entry, put `Reference: Unpublished` in the workbook and
accept that the benchmark pack cites `Unpublished` instead of a DOI.

### New charged entry

Charged collections need no workbook sheet. Add the molecular document, the
benchmark XYZ and the `chargedBenchmarks` registry entry, and use the process
matching the removal: `valence_ionization` or `satellite_ionization` (sector
and one-based root in `source`), `core_ionization` (an `ionization` block with
`element`, `atomic_shell`, `hf_orbital_index`, `assignment_ambiguous`), or
`double_ionization`. The benchmark file goes under
`charged/<COLL>/geometries/`; DIP records reuse the valence-IP files. Keep
`benchmark_xyz` on the transition (and on the state when it is set there
already), plus `uncertainty`, `quasiparticle_weight` and `settings` where the
source reports them.

`scripts/check_charged_metadata.py` rebinds every valence and satellite label
to `data/valence-state-metadata.json` using at least three identical FCI
energies across four bases, so a renumbered or relabelled valence entry fails
there.

### New property dataset

Transcribe the paper into `data/properties/<name>.json` with an importer in
`scripts/` that records the PDF checksum and checks expected row counts (see
`import_esa_properties.py`). Document the scope and the conventions in
`data/properties/README.md`. Link records from molecular documents with
`property_records` entries: `path`, `record_id`, `geometry_id`, where
`record_id` exists in that file and its canonical geometry matches
(`validation.validate_property_records`). Add the publication step in
`website/property_publication.py` if the dataset needs a site view, and the
review decisions in `data/audits/`.

## Exploring the data

Read the maintained documents through `website/molecular_data.py`; it exposes
the v2 view that all utilities use.

```python
import sys; sys.path.insert(0, 'website')
from molecular_data import read_molecule, state_transitions, curated

record = read_molecule('data/json/MAIN/water.json')
for state, transition in state_transitions(record):
    tbe = next((r['value'] for r in curated(transition['references'])
                if r['method'] == 'TBE' and r['basis'] == 'aug-cc-pVTZ'), None)
    print(state['label'], state['multiplicity'], transition['process'], tbe)
```

Useful pieces:

| Need | Call |
| ---- | ---- |
| states with their owning transition | `state_transitions(record)` |
| drop regenerated workbook rows | `curated(items)` |
| wide neutral table (the legacy columns) | `excitation_fields(record, state, transition)` |
| flat site rows | `molecular_views.collection_rows(records)` |
| collection directory of a group | `collection_path('core_IPs')` |
| all documents | `molecular_documents(root)` |

Command line, from the repository root:

```bash
PYTHONPATH=scripts python -P scripts/print_excitations.py data/json/MAIN/water.json
PYTHONPATH=scripts python -P scripts/filter_json.py data/json/MAIN singlets.json --spin 1
PYTHONPATH=scripts python -P scripts/statistics.py data/json/MAIN --print-graphs
PYTHONPATH=scripts python -P scripts/quest_diet.py data/json/MAIN --size 50
```

`print_excitations`, `filter_json`, `json2csv`, `json2parquet`, `statistics`
and `quest_diet` need `rich`, `pandas`, `pyarrow`, `numpy`, `matplotlib`
(`--print-graphs`) or `optuna` (imported unconditionally by `quest_diet`).
None of those are in `website/requirements.txt`; install them when you use
those scripts. Plain `jq` works well for single documents:
`jq -r '.states[] | select(.multiplicity == 1) | .label' data/json/MAIN/water.json`.

After a build, `site/` holds the projections: `data/<COLL>.json` (legacy flat
tables), `data/v2/collections/<COLL>.json` (compact indexes used by the site),
`data/v3/QUESTDB-v3.zip` (the published archive) and
`data/workbook-reconciliation.json` (unmatched workbook rows).

## Verification

The commands below are the CI job, in order. They pass on a clean checkout of
`9220016` with Python 3.12 and Node 22.

```bash
python3 -m venv .venv && .venv/bin/pip install -r website/requirements.txt

.venv/bin/python -P scripts/check_reference_corrections.py
.venv/bin/python -P scripts/check_metadata_corrections.py
.venv/bin/python -P scripts/check_charged_metadata.py
.venv/bin/python -P scripts/check_two_photon_data.py
.venv/bin/python -P scripts/check_property_data.py
.venv/bin/python -P scripts/check_chrayteh_main.py
.venv/bin/python -m unittest discover -s website -p 'test_*.py'   # 43 tests, 4 s
node website/test_properties.cjs
.venv/bin/python website/build.py --with-workbooks                # 65 s
.venv/bin/python -P scripts/update_molecular_json.py --check --built-site site
.venv/bin/python -P scripts/audit_coverage.py --check
node website/test_energy_views.cjs
.venv/bin/python -P scripts/check_structured_exports.py
.venv/bin/python -P scripts/write_schema_examples.py --check
test ! -e site/data/v2/QUESTDB-v2.zip && test ! -e site/data/v2/molecule.schema.json
```

The last line guards the retirement of the v2 archive: it must not reappear
in `site/`.

`update_molecular_json.py --check` without `--built-site` rebuilds the
archive itself, so it takes another minute. After a data edit, the loop is:
`update_molecular_json.py --write`, then the checks above, then inspect
`git diff`. `--write` canonicalizes formatting, so a hand-indented file comes
out byte-identical to the committed layout.

If `python3 -m venv` is unavailable (no `ensurepip`), `uv venv` works.

## Traps

- `-P` removes the script directory from `sys.path`. Scripts that import a
  sibling (`from quest_data import ...`) then fail with
  `ModuleNotFoundError: quest_data`. Use `PYTHONPATH=scripts` as above.
- Which module `import statistics` resolves to depends on `-P`. Run from the
  repository root without `-P`, it picks `scripts/statistics.py`, which fails
  on its numpy import. CI passes `-P` to the check scripts; keep that flag.
- Never round-trip a workbook through `openpyxl` and `save()`. It drops the
  cached values of formula cells, which the importer reads with
  `data_only=True`. The Acetaldehyde `TBE/AVTZ` cell is a formula; after one
  save the whole refresh reported 872 unresolved rows. Edit workbooks in a
  spreadsheet application.
- Changing a curated TBE without the matching workbook cell breaks the
  anchor match and the refresh stops with
  `Unresolved source assignments (unresolved)`. The tolerance is 5e-5.
- `scripts/json2csv.py` writes `<stem>.csv` next to each input, inside
  `data/json/<COLL>/`. `quest_diet.py` writes `diet_subset_<N>.json` and
  `statistics.py --print-graphs` writes `plots/` in the current directory. Run
  them on a copy, or clean up before committing.
- `.gitignore` covers `/site/` and `/website/__pycache__/`, not
  `scripts/__pycache__`. Remove it after running a utility.
- `molecular_v3.EXAMPLES` names seven specific documents. Renaming one of
  them (water, formaldehyde, carbon monoxide, CuH, and the three charged
  examples) fails the build.
- `data/schema/molecule-v2.schema.json` looks historical, but it is the schema
  `validation.py` enforces on the normalized record. Do not delete it.
- `data/json/README.md` mentions `scripts/xlsx2json.py`; it is a nine-line
  alias of `update_molecular_json.py`, not a separate importer.

## Where to read more

| Question | File |
| -------- | ---- |
| v3 layout, states, transitions, registries | `docs/molecular-json-v3.md` |
| v2 normalized record and notation | `docs/molecular-json-v2.md` |
| neutral data, methods, feature codes | `data/README.md` |
| charged collections and bases | `charged/README.md` |
| geometries and benchmark mapping | `geometries/README.md` |
| property sources and conventions | `data/properties/README.md` |
| website behaviour and downloads | `website/README.md` |
| remaining migration work | `docs/data-migration-plan.md` |
| current import and review status | `data/audits/migration-status-2026-12-09.md`, `data/audits/coverage-inventory.md` |
| schemas | `data/schema/molecule-v3.schema.json`, `data/schema/molecule-v2.schema.json` |

Commit messages follow `CONTRIBUTING.md`: `type: short summary`, one topic per
pull request, CI green before merge.
