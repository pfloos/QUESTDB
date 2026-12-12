# Molecular JSON v3

The website generates the full [state-centric JSON v3 archive](https://pfloos.github.io/QUESTDB/data/v3/QUESTDB-v3.zip).
The [v3 contract and representative examples](../../docs/molecular-json-v3.md)
describe its layout and exact round-trip verification.

QUESTDB maintains 277 molecular JSON files across the neutral and charged
collections. The neutral files are in this directory, and the charged files
are in [`charged/`](../../charged/README.md). The full [format contract](../../docs/molecular-json-v3.md) describes
states, transitions, measurements, charge, geometry and provenance. The
[working checklist](../../docs/data-migration-plan.md) records completed migration tasks and the unresolved scientific assignments
kept explicitly separate. See the [v1.4.0 release notes](../../docs/releases/v1.4.0.md).

The current schema revision (3.1) stores only the numerical `value` in each
measurement, with formatting applied at display time. Historical v3.0 archives
remain readable.

## Layout

- `MAIN/`, `RAD/`, `CHROM/`, `BIO/`, `TM/`: charge-conserving excitations.
- [`charged/valence_IPs/`](../../charged/valence_IPs/): valence ionizations and satellites.
- [`charged/core_IPs/`](../../charged/core_IPs/): all core sites grouped into one file per molecule.
- [`charged/DIPs/`](../../charged/DIPs/): singlet and triplet double ionizations.
- `manifest.json`: document hashes, source hashes and coverage counts for both sets.
  Each entry in `files` has the form `collection/molecule.json`. Use `collection_paths`
  to locate its directory from the repository root. The downloadable ZIP stores
  the entries directly under their collection names.

The manifest is deterministic. It contains no changing build timestamp or
current Git revision. Git history identifies each version. The website archive
may additionally record its build revision.

## Source precedence during migration

1. Reviewed values and assignments in the molecular files provide the
   accepted references and curated method values. Documented correction
   ledgers and the reference checks apply to these records.
2. The importer adds detailed measurements from the **repository XLSX files**,
   including other bases and calculation settings. Original values, cells,
   component labels and settings remain available in the molecular records.
3. Conflicting measurements are retained as source evidence. Their presence
   does not automatically make them an accepted benchmark result. The
   [comparison review](https://pfloos.github.io/QUESTDB/data/workbook-energy-conflicts.json)
   lists ambiguous method/basis combinations. Existing curated combinations
   keep priority until a source-specific decision is recorded.
4. A malformed basis label stays explicitly unresolved. No basis is guessed
   from numerical agreement. The standard neutral default remains aug-cc-pVTZ
   only where the source has no overriding explicit basis label.
5. Published charged-state descriptions and the core provenance CSV supplement
   the molecular metadata. Source array indices remain distinct from reported
   symmetry roots. Standalone property-paper datasets retain their documented
   scopes where canonical state or geometry corroboration is unavailable.

The scripts and website read the molecular files from both locations. The website also generates flat
collection JSON for older clients. Historical source paths refer to the Git
revision recorded in the [retirement ledger](../audits/retired-json-sources.json).
That ledger includes each retired file's SHA-256 checksum. Neutral row metadata
needed by the wide-table utilities is retained in the state source locator and context referenced by `source_ref`.
The [website guide](../../website/README.md#structured-data-and-properties)
describes the public downloads.

## Update workflow

Work in the QUESTDB checkout, using the Python environment with the website
dependencies installed:

```bash
python -m pip install -r website/requirements.txt
python -P scripts/update_molecular_json.py --write
python -P scripts/update_molecular_json.py --check
```

Both commands rebuild in a temporary directory using the committed workbooks
and the curated measurements in the molecular files. For a reviewed correction or
new charged result, edit the molecular record, then run `--write` to refresh
the workbook measurements and manifest. Edit the corresponding repository
workbook for a correction to a workbook measurement. Review the resulting diff
and commit the source and molecular changes together. The refresh validates
every document and blocks on unmatched workbook assignments.

For changes to multireference sources or the historical diet, see the
[maintenance workflow](../../docs/data-maintenance.md) for the crosswalk, diet,
coverage inventory and schema-example refresh steps.

CI performs a full website build and then uses
`python -P scripts/update_molecular_json.py --check --built-site site` to check
freshness without repeating that build. New unmatched source rows, sheets or multiplicity conflicts also block
regeneration; they cannot silently disappear from the molecular dataset.
A change to a source file or curated measurement requires a manifest refresh.
