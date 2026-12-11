# Historical molecular JSON v2: internal normalization contract

The maintained format and public molecular archive are now [v3](molecular-json-v3.md). This guide documents the lossless internal representation used by validation and tabular consumers.

Schema version 2, revision 1 is the common molecular envelope for neutral
excitations, valence ionizations/satellites, core ionizations and DIPs. This
contract applies to the [neutral files](../data/json/README.md), the
[charged files](../charged/README.md), and the generated exports. The website
builds its energy and state indexes from these molecular files. The
[working checklist](data-migration-plan.md) tracks the remaining stages.

## Organisation and identity

The target organisation is one file per molecule **within a collection**,
with the same canonical `molecule_id` across collections. Different documented
geometries have separate geometry IDs. `states` and `transitions` are distinct
arrays; a transition references its two states by ID. An electronic-state ID
and a transition ID occupy different namespaces. Historical IDs are retained.
The initial `gs` state is local to the molecular document, not a global ID.

Every document records `schema_version`, `schema_revision`, `collection`,
`molecule_id`, `name`, `formula` and `reference_charge`. The JSON Schema is
[`molecule-v2.schema.json`](../data/schema/molecule-v2.schema.json).

## States and canonical notation

Every state has `id`, `label`, `charge`, `multiplicity`, `spatial_symmetry`,
`symmetry_root` and `properties`. Unreported quantum numbers are null.
`spatial_symmetry`, when reported, separates:

| Field | Meaning | Example |
| --- | --- | --- |
| `symbol` | Irrep/term symbol, with explicit Greek names | `A`, `Pi`, `Sigma` |
| `index` | Numerical irrep index | `1`, `2`, null |
| `inversion` | Inversion parity | `g`, `u`, null |
| `reflection` | Reflection sign | `+`, `-`, null |
| `primes` | Number of primes | 0, 1, 2 |

Canonical compact LaTeX labels are derived from these fields: `^1A_1`,
`^3\Sigma_u^-`, or `2 ^2B_1`. A prime is not a reflection sign.
The original neutral label (including a fluorescence annotation) remains in
`state.source.label`; the repeated-label occurrence remains in
`state.source.occurrence`. Source metadata outside the measurement lists is
retained in `state.source.metadata` for the neutral wide-table projection.
Fluorescence itself is a transition process.

`symmetry_root` is an explicitly reported root within a symmetry. It is not
the source array index (`state.source.root` for charged data), repeated-label
occurrence, or ordinal position in the file. Neutral roots that are not
explicitly reported remain null. Source ambiguities in charged descriptions
remain attached as `source_label_review_notes`.

Core targets additionally carry `ionization` metadata: element, atomic-shell
character, site, HF molecular orbital index, ambiguity and provenance. Atomic
`1s` character is not an HF orbital index. DIP multiplicity is explicit; an
unreported spatial symmetry is null. A neutral initial-state multiplicity is
not inferred from an excited-state multiplicity.

## Charge semantics

`charge` is the actual system charge. `reference_charge` is the initial-system
charge. Neutral excitation conserves charge, including excitation of a cation.
The geometry registry records nonzero charges and their TeX source lines;
unmarked registry entries use charge zero. CO+, CH2O+, N2+ and the three
streptocyanines are explicitly +1 in the repository geometry TeX.
Their ground and neutral-excited states therefore both have charge +1.

Validation enforces changes of 0 for excitation/fluorescence, +1 for valence,
satellite or core ionization, and +2 for double ionization. The state array
must contain every referenced state and have unique IDs. Transition IDs are
also unique within each document.

## Transition character

Neutral transitions retain the source code in `orbital_character.source_code`.
`status` distinguishes `assigned`, `unreported` and `unresolved`; `kind`
distinguishes orbital, mixed and double excitations. Each interpreted component
has explicit `initial_orbitals` and `final_orbitals` arrays. For example,
`ppi` means `["pi"]` to `["pi*"]`, and `n3p/ppi` has two source components.
The orbital labels describe the source character, not a quantitative expansion
or a localized atom assignment.

Empty or `n.d.` character is unreported. The uncommon source codes `pis`,
`ns` and `ppi/nsp` remain unresolved rather than receiving an inferred meaning.
The former state-level `transition_type` source code is temporarily retained
for compatibility; use the transition's `orbital_character` for new clients.

## Measurements and source precedence

A measurement records `observable`, `value`, `unit`, `method`, `basis` and
`source`, with settings, uncertainty, source precision, components or derivation
where available. Energy units are eV, oscillator strengths are dimensionless
(`1`), and single-excitation percentages use `%`. Unknown source diagnostic
units remain null. An energy with null standardized basis must have
`basis_status: unresolved` and a nonempty `basis_source_label`.

For neutral energies, the established default is aug-cc-pVTZ; an explicit
basis takes precedence. TBE references retain their construction and safety
annotations. Method results, references and transition properties remain
separate. State properties describe the state rather than a transition.

A measurement can carry `additional_sources` when the same value appears at
multiple source locations. A state or transition can also carry `property_records`.
Each link identifies a standalone record by its repository `path`, `record_id`,
and canonical `geometry_id`. The published dataset is available under `data/v2/`
using the same filename. Values derived from supplemental tables are included
in that published dataset.

`printed_value` and the website display neutral excitations and valence
ionizations to three decimal places in eV, and core ionizations to two.
DIPs are displayed to three decimal places. Presentation uses decimal
half-up rounding. ADC(2.5) values are the arithmetic mean of the corresponding
ADC(2) and ADC(3) values, rounded to three decimal places. The numerical
`value`, machine-readable CSV/Parquet exports and benchmark calculations
retain the stored precision. Original workbook headings and values remain
available under `source`.

No-IPEA variants use the common names `CASPT2 (No IPEA)` and
`CASPT3 (No IPEA)`. The original workbook method name remains in
`source.method_header`. The presentation convention does not apply to
reported uncertainties, quasiparticle weights or benchmark error statistics.

The current export retains accepted curated references and all linked source
measurements. Conflicting workbook combinations remain explicit review items.
These are not alternative calculations to mix automatically into a benchmark.
The existing comparison-selection audit remains in force during migration;
the repository-visible molecular directory documents source precedence and
provides deterministic regeneration and freshness checks.

## Examples and checks

These small examples are selected from actual source-backed exports and validate
against the same schema; they contain a subset of methods/states for readability:

- [Neutral water excitation](examples/molecule-v3-neutral.json)
- [Water valence IP and satellite](examples/molecule-v3-valence.json)
- [Both carbon and oxygen core sites of CO](examples/molecule-v3-core.json)
- [Singlet/triplet water DIPs and corrected dynamic pp-BSE settings](examples/molecule-v3-dip.json)

```bash
python -m pip install -r website/requirements.txt
python -m unittest discover -s website -p 'test_*.py'
python website/build.py --with-workbooks
python -P scripts/check_structured_exports.py
python -P scripts/write_schema_examples.py --check
```

The builder validates every molecular document before creating the archive.
Schema checks cover field types, units, processes, explicit unresolved bases
and known settings. Additional semantic checks cover referential integrity,
canonical notation, unique IDs and physical charge changes. The scientific
source-specific checks still apply independently.

The standalone ESA/FCI/2021 property datasets retain their documented source
scopes and paper-local states. Their complete common-schema integration and
canonical electronic-state binding are P9, not a consequence of matching
molecular coordinates.
