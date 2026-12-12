# Molecular JSON v3: maintained state-centric format

The [state-centric archive](https://pfloos.github.io/QUESTDB/data/v3/QUESTDB-v3.zip)
contains all 277 maintained molecular documents. The repository files in
`data/json/` and `charged/` use v3 directly, and the website and utility
scripts read them through the lossless normalized representation. Builds
verify the schema and exact scientific round trips. The former v2 molecular
archive is no longer published; historical files remain available in Git.

## Organisation

A document represents one molecule within a collection. The molecule-level
metadata is followed by the registered geometries and electronic states.
Each state contains its quantum numbers, grouped state properties and
associated transitions. The original state and transition IDs are retained.

- A vertical excitation or ionization belongs to its final electronic state.
- A fluorescence transition belongs to its initial excited state.
- Excited-state absorption can use the same explicit initial and final
  state IDs, after the source state assignment has been verified.

Each transition has explicit `from`, `to`, `process`, `geometry_id` and
`id` fields. Each transition is stored once. Geometry variants retain
their canonical geometry IDs and registry entries. Permanent dipoles stay
with their electronic states; oscillator strengths and transition moments
stay with their transitions. Grouped measurements use the observable as
the key and specify a common unit when every measurement shares that unit.

State labels use readable Unicode term notation, with the original compact
LaTeX label retained as `label_latex` wherever the display differs.
Unassigned quantum numbers and source review notes remain explicit.

## Calculations, settings and provenance

The `energies` object contains `unit`, `references` and `calculations`.
Method results and theoretical best estimates retain separate arrays.
A numerical row records the method, basis, value, uncertainty and other measurement metadata as applicable. Since schema
revision 1, the redundant `printed_value` field is absent; display precision is
computed from `value`. Source-reported text and precision stay in original
source archives or provenance where applicable.

Rows with identical scientific payloads within the same state or transition
and measurement group are coalesced. Every original occurrence is preserved
in the `sources` array. Distinct settings, values, components, diagnostics,
uncertainties and other scientific metadata yield distinct rows. Unknown
settings remain unknown. The conversion does not infer gauge, software,
or calculation equivalence from numeric agreement alone.

`source_registry.contexts` holds shared source context such as paths, sheets
and rows. `source_registry.locators` holds compact references to those
contexts plus cell/field locators and original source values. A measurement
source occurrence records its primary source and any `additional_sources`
or `multireference_source`. The original record positions are retained for
reconstructing the v2 arrays in their original order. These positions are
serialization metadata, unrelated to physical symmetry roots.

`calculation_settings.profiles` holds complete settings, with separate
`active_spaces` and `state_averages` registries for shared multireference
references. Settings variants remain independent.

`property_records` continues to identify the reviewed standalone data
by path, record ID and geometry. Their numerical arrays are available in
the source datasets. The remaining P9 state crosswalk and source reviews
continue to apply.

## Representative documents

Each linked example is a complete molecular file from the same archive.
Smaller, source-backed [repository examples](examples/) illustrate the neutral,
valence, core and double-ionization formats, plus dedicated property and
multireference examples. See the [maintenance guide](data-maintenance.md).

| Document | Features |
| --- | --- |
| [Water](https://pfloos.github.io/QUESTDB/data/v3/examples/MAIN-water.json) | Vertical excitation, reference energies, properties and overlapping sources |
| [CuH](https://pfloos.github.io/QUESTDB/data/v3/examples/TM-CuH.json) | Active spaces, state averaging, IPEA and frozen-core variants |
| [Formaldehyde](https://pfloos.github.io/QUESTDB/data/v3/examples/MAIN-formaldehyde.json) | Vertical absorption and fluorescence at different geometries |
| [CO](https://pfloos.github.io/QUESTDB/data/v3/examples/MAIN-carbon_monoxide.json) | Multiple same-symmetry states |
| [Water valence IPs](https://pfloos.github.io/QUESTDB/data/v3/examples/valence_IPs-water.json) | Cationic states and satellites |
| [CO core IPs](https://pfloos.github.io/QUESTDB/data/v3/examples/core_IPs-carbon_monoxide.json) | Core-hole sites, quasiparticle weights and regularization settings |
| [Water DIPs](https://pfloos.github.io/QUESTDB/data/v3/examples/DIPs-water.json) | Double ionization and singlet/triplet final states |

The [manifest](https://pfloos.github.io/QUESTDB/data/v3/manifest.json)
reports coverage, numerical rows, original source occurrences, uncompressed
file sizes and line counts for each molecule, along with the totals.

## Schema and verification

The [v3 schema](../data/schema/molecule-v3.schema.json) describes the nested
state, transition, measurement and registry structure. The converter in
[`website/molecular_v3.py`](../website/molecular_v3.py) provides `to_v3`
and `to_v2` for programmatic conversion. The full site build validates the
v3 schema for each document and checks exact reconstruction of the validated
v2 record, including its state identities, numeric values, ordering, source
roles, settings, property links and metadata.

To build the archive:

```bash
python -m pip install -r website/requirements.txt
python -m unittest discover -s website -p 'test_*.py'
python website/build.py --with-workbooks
```

The generated files are in `site/data/v3/`.

### Multireference source variants

A calculation with `multireference_variant: true` is a source-level result linked to the canonical transition but not selected as a primary benchmark. Its `source_relationship` distinguishes higher precision, a competing value, an independent calculation, or distinct settings. The provenance registry preserves the DOCX table, row, column and variant index. The settings profiles preserve printed active-space and state-average alternatives without choosing unreported assignments. The Explorer state details show these source calculations separately from the primary energy matrix.
