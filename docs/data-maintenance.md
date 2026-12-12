# Maintaining and extending QUESTDB

QUESTDB uses the [state-centric molecular JSON v3 contract](molecular-json-v3.md)
for all curated neutral and charged data. The source workbooks, multireference
DOCX tables, and registered property studies remain available in the repository.
Only calculations from the Loos and/or Jacquemin groups and their collaborations
belong in the benchmark datasets. Independent literature/experimental comparisons
are bibliography or provenance; Columbus calculations are excluded.

## 1. Choose the right collection and registered geometry

| Data | Repository directory |
| --- | --- |
| General, radical, chromophore, biological and transition-metal excitations | [data/json/](../data/json/) |
| Valence ionizations and satellites | [charged/valence_IPs/](../charged/valence_IPs/) |
| Core ionizations | [charged/core_IPs/](../charged/core_IPs/) |
| Double ionizations | [charged/DIPs/](../charged/DIPs/) |
| Study-specific spectroscopic properties | [data/properties/](../data/properties/) |
| Multireference active spaces and source tables | [data/cas/](../data/cas/) |
| Molecular geometries and canonical identifiers | [geometries/registry.json](../geometries/registry.json) |

Use the canonical ground-state geometry for a vertical excitation or ionization.
Fluorescence, relaxed excited states, isomers and conformers must retain explicit
geometry identities. A coordinate match alone does not establish electronic
state identity. Preserve known transition IDs across metadata corrections.
Do not assign a physical symmetry root merely from row order.

## 2. Add or correct results

Use the source-backed examples in [docs/examples](examples/) as templates:

- [Neutral vertical excitation](examples/molecule-v3-neutral.json)
- [Valence IP and satellite](examples/molecule-v3-valence.json)
- [Core IP](examples/molecule-v3-core.json)
- [DIP](examples/molecule-v3-dip.json)
- [Oscillator strengths and property links](examples/molecule-v3-property.json)
- [Multireference source variants and settings](examples/molecule-v3-multireference.json)

For each measurement, identify method, basis, observable, unit and provenance.
Include settings, uncertainties, gauge, software and frozen-core/orbital-response
choices when reported. Leave unreported fields unknown. Preserve the source
precision: use the numerical `value` alone. Neutral and valence energies are
*displayed* to three decimals, core energies to two. Do not round away the
numeric value or add a second display string to a measurement.

A primary benchmark energy and a more precise or settings-dependent source
variant are not interchangeable. Linked multireference variants use
`multireference_variant: true` and retain their original source locator. They
appear separately in website state details and do not affect primary error
statistics. An explicitly corrected primary value requires source evidence and
a documented correction ledger.

Add standalone property tables to the source registry and retain source state
and geometry IDs. Map to canonical state IDs only when independent energies,
quantum numbers and the geometry corroborate the assignment. Otherwise keep
the source-local property row available without claiming a canonical match.

## 3. Rebuild and validate

From the repository root, create a Python environment with the documented
dependencies and run:

```bash
python -m pip install -r website/requirements.txt
# Regenerate the MR crosswalk when its source or assignments change, and review the diff.
python -P scripts/review_multireference.py --write
python -P scripts/update_molecular_json.py --write
python -P scripts/refresh_diet_subsets.py --write
python website/build.py --with-workbooks
python -P scripts/audit_coverage.py --write
python -P scripts/write_schema_examples.py
```

Then verify the source assignments, molecular records, and export:

```bash
python scripts/check_reference_corrections.py
python -P scripts/check_metadata_corrections.py
python -P scripts/check_charged_metadata.py
python -P scripts/check_two_photon_data.py
python -P scripts/check_property_data.py
python -P scripts/check_chrayteh_main.py
python -P scripts/review_multireference.py --check
python -P scripts/refresh_diet_subsets.py --check
python -m unittest discover -s website -p 'test_*.py'
node website/test_properties.cjs
node website/test_property_tables.cjs
node website/test_energy_views.cjs
python -P scripts/update_molecular_json.py --check --built-site site
python -P scripts/audit_coverage.py --check
python -P scripts/check_structured_exports.py
python -P scripts/write_schema_examples.py --check
```

The [coverage inventory](../data/audits/coverage-inventory.md) must be regenerated
after changing input data or publication projections. Check the diffs of the
source files, manifest, and coverage report. A stale or ambiguous mapping is a
review item, not permission to infer new values.

The 50-state diet is a fixed historical membership; its refresh updates values
and statistics, not the genetic optimization. New optimized subsets are created
separately with [quest_diet.py](../scripts/quest_diet.py).

## 4. Release checklist

- All scientific correction and schema tests pass; no unexplained unprojected
  finite energies, dangling source links or duplicated property selectors.
- Known source ambiguities are documented and excluded from inferred assignments.
- The GitHub Pages deployment from the intended commit passes.
- Check Explore, Benchmark, spectra, Properties, geometry viewers, and downloads
  on the deployed website. Verify method/basis selectors, state labels, and
  reported precision.
- Review changes against the previous release and publish release notes with
  the exact commit and documented remaining source-review limitations.
