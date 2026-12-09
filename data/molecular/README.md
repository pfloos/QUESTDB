# Molecular JSON v2

This directory contains 277 validated molecular JSON files, organised by
collection. It is generated from the scientific sources committed to the
repository. The full [format contract](../../docs/molecular-json-v2.md) describes
states, transitions, measurements, charge, geometry and provenance. The
[working checklist](../../docs/data-migration-plan.md) tracks the website cutover
and remaining integration work.

## Layout

- `MAIN/`, `RAD/`, `CHROM/`, `BIO/`, `TM/`: charge-conserving excitations.
- `valence_IPs/`: valence ionizations and satellites in one file per molecule.
- `core_IPs/`: all core sites grouped into one file per molecule.
- `DIPs/`: singlet and triplet double ionizations.
- `manifest.json`: document hashes, source hashes and coverage counts.

The manifest is deterministic. It contains no changing build timestamp or
current Git revision. Git history identifies each version. The website archive
may additionally record its build revision.

## Source precedence during migration

1. Reviewed values and assignments in the existing curated JSON records remain
   the accepted references and method values for their existing combinations.
   Documented correction ledgers and the reference checks remain applicable.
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
   scopes until the common-schema integration stage.

The original JSON files currently remain curator inputs and compatibility
sources. Changing the website's primary interface to these molecular files is
the next stage. This directory already makes the new structure inspectable,
versioned and reproducible; it does not remove source records or overwrite
unresolved scientific disagreements.

## Update workflow

Work in the QUESTDB checkout, using the Python environment with the website
dependencies installed:

```bash
python -m pip install -r website/requirements.txt
python -P scripts/update_molecular_json.py --write
python -P scripts/update_molecular_json.py --check
```

Both commands rebuild directly from the checkout in a temporary directory.
They do not use chat attachments or an old downloaded archive. The update
validates every molecular document before writing. It modifies only generated
files listed in the manifest, refuses unmanaged JSON files, and reports changed
or obsolete files. Inspect the diff and the relevant scientific review before
committing source and generated changes together.

CI performs a full website build and then uses
`python -P scripts/update_molecular_json.py --check --built-site site` to check
freshness without repeating that build. New unmatched source rows, sheets or multiplicity conflicts also block
regeneration; they cannot silently disappear from the molecular dataset.
A change to an input file's hash or to
a molecular document causes the check to fail until the generated records are
updated. Do not edit the generated files by hand.
