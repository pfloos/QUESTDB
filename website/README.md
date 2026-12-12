# QUESTDB website

The explorer builds from the same Git checkout as the database. The build
requires Python 3.12 and Git. The published output contains only static files.

```bash
python3 -m pip install -r website/requirements.txt
python3 website/build.py --with-workbooks
python3 -m http.server 8000 --directory site
```

Open http://localhost:8000. Serve the directory over HTTP so the browser can
load the JSON collections. Explore, Benchmark, molecule pages and benchmark
packs use indexes generated from the versioned molecular JSON and the geometry
registry. Explore displays 40 records per page and exports the full filtered
result as CSV with state IDs, source URLs and the commit.

The v1.4.0 release covers 1,534 charge-conserving transitions and 230 charged transitions. The homepage counts neutral and charged states separately. Charged counts use
distinct state IDs, so additional methods and basis sets do not inflate the total.

## Explore

Search accepts a molecule name, formula, source alias, or state text. Formula
matches preserve separate isomers. The formula index is generated from XYZ
element counts. Common names and display formulas that differ from those
counts are maintained in `catalog.py`.

Explore and Benchmark include a multiselect **Transition type** filter for
recorded orbital assignments (for example π → π* or n → π*), Rydberg
transitions and double excitations. Missing neutral assignments appear as
**Unspecified**. Charged collections have no neutral orbital assignments,
so this filter is hidden in their Benchmark view. Source codes are trimmed;
uncommon legacy labels are retained verbatim rather than inferred. Shared
benchmark links preserve transition-type selections.

The molecule page gathers states from all associated collections and puts
the canonical geometry first. It also lists separately documented structures
and provides direct XYZ downloads and a ball-and-stick preview with inferred
bonds. A charged state can also link to its original benchmark XYZ. Neutral
fluorescence entries use their documented excited-state structures.
All other geometry downloads use the [registry](../geometries/registry.json).

The state view displays the source JSON, collection citation, reference
method, basis correction and reliability annotation when recorded, plus a
method × basis table. Corrections with documented previous values and reasons
can be added to `REFERENCE_REVISIONS` in `catalog.py`. Neutral method energies
without an explicit basis label use aug-cc-pVTZ (AVTZ).

Molecule spectra use the TBE/AVTZ vertical energies and reported oscillator
strengths of the chosen collection. The broadening is a normalized Gaussian
or Lorentzian with an adjustable FWHM (default 0.20 eV). Each curve's line areas
are weighted by oscillator strength. Reported zeros remain clickable on the
baseline and unreported strengths appear on a separate row. Spectrum exports
include the sampled curve, transitions, line shape, FWHM and source revision.

## Benchmark

Options within a filter are combined with OR. Separate filters are combined
with AND. Select exact method/basis combinations to compare a particular
pair such as one method at one basis against a different method at another.
Neutral references are TBE/AVTZ and, where available, TBE/AVQZ. Charged
references are sCI at the selected basis, even when a method uses another
basis. Valence IPs, satellites and DIPs align by the one-based position in
their source arrays. Check the source and citations for state assignments.

The default sample is the intersection across selected method/basis
combinations. Coverage counts are measured before this intersection.
With **Shared states only** cleared, each method uses all eligible states
that it covers. The violin plot overlays the individual states on the
smoothed signed-error distribution.

Share links restore the filters, reference and plot, and report when the
site has moved to a different commit. The plotted-data and statistics CSVs
include the source commit and exact state IDs.

Ready-to-run packs are listed in Benchmark and linked from Downloads.
The catalog covers all five neutral collections and the Diet-50 subset,
plus valence ionizations, valence satellites, core ionizations, and double
ionizations. Charged packs use sCI at aug-cc-pVTZ, or aug-cc-pCVTZ for core
ionizations. Diet-50 and the core-IP pack have fixed membership
(`benchmark-cases.json`). The other packs follow the available references
in their collections. Every ZIP includes the exact XYZ files, reference
energies and source metadata, citations, and a blank results CSV. To
reproduce an older pack, check out its source commit and rebuild the site.

Missing charged energies are omitted and missing uncertainties or weights
remain blank. The separate core-IP output lacks a molecule,
site, and method identifier. It is archived as [an unassigned output](../data/audits/core-ip-unassigned-output.json).

For core ionizations, `evGF2@HF` and `qsGF2` use SRG regularization with
flow parameter `s = 1`. The core-IP benchmark and state-details views
display this setting. The `evGW@HF` and `qsGW` core-IP data use `s = 500`.

## Publish

Set **Settings → Pages → Build and deployment → Source** to **GitHub
Actions** in `pfloos/QUESTDB`. The **QUESTDB website** workflow builds on
pull requests and publishes on pushes to `main`. Run it manually for the
first deployment if the initial push happened before Pages was enabled.

Check the published explorer at https://pfloos.github.io/QUESTDB/. The
snapshot shown on the page should match the intended source commit.

See the [release notes](../docs/releases/v1.4.0.md) and [maintenance guide](../docs/data-maintenance.md) for the validated release and update workflow.

The [legacy website](https://lcpq.github.io/QUESTDB_website/) displays a
move notice. Its source and history are in
[`LCPQ/QUESTDB_website`](https://github.com/LCPQ/QUESTDB_website).

## Unpublished additions and pending geometries

The [December 2026 CHROM additions](../data/CHROM-additions-2026-12-08.md) use `Reference: Unpublished` in their source JSON. Their details and benchmark citations do not link to an earlier collection paper. `pendingSpecies` in the geometry registry supports explicit molecule names, formulas, and search while corrected coordinates are awaited. Such states remain available in the online benchmark; benchmark ZIPs list them in `geometry-pending.csv` separately from cases with runnable geometries.

All five December 2026 CHROM geometries are now validated and registered, including Selenoindigo (Model). The CHROM benchmark ZIP contains all 203 states and 23 XYZ files, with no pending-geometry exclusions.

## Structured data and properties

State labels distinguish leading symmetry-root numbers from multiplicities.
In the ESA tables, a leading numeral is a root number. In FCI property
labels, a multiplicity is shown as a superscript. Symmetry indices, parity,
and geometry indices such as S₀ are typeset on the site. Downloaded source
labels retain the original notation.

The versioned [molecular documents](../data/json/README.md) feed the
website's `data/v2/collections/<collection>.json` indexes. Each index carries
the curated measurements and state metadata needed for browsing. Shared
method and basis entries are stored once per collection. Benchmark and state
details load additional reviewed calculations on demand. The build verifies
the molecular file hashes, and CI independently regenerates the data from
repository sources to detect stale files.

The published flat `data/<collection>.json` files remain available for
existing consumers. The build generates them from the molecular records,
with the same field names and stable state IDs. Their source links point to
the current molecular file. Historical per-molecule and per-site inputs are
available at the Git revision recorded in the
[retirement ledger](../data/audits/retired-json-sources.json). Prefer the schema-documented molecular JSON
for new scripts, since website indexes may change with the interface.
The sole maintained and published molecular format is the state-centric
`data/v3/QUESTDB-v3.zip`, with grouped properties and energies, shared source
and calculation settings registries, and exact normalization checks for every
molecule. The [v3 contract and examples](../docs/molecular-json-v3.md) and
[`molecule-v3.schema.json`](../data/schema/molecule-v3.schema.json) describe
the nested state structure. The former v2 molecular ZIP is no longer published.
The compact collection indexes and source-specific property datasets remain
available at their existing paths to preserve website compatibility.
Measurements record an observable, numeric value, method, basis, units, and
source. The numeric `value` is the sole measurement value; the display formats
neutral and valence energies to three decimals and core energies to two.
ADC(2.5) retains its established decimal half-up rounding to three decimal
places. Other numeric values retain source precision. Every energy declares its basis. The neutral default is aug-cc-pVTZ when
the source provides no overriding basis.

References carry their construction and safety annotation where available.
Charged records retain their original benchmark geometry, source sector and
root, uncertainty, quasiparticle weight, and documented regularization settings.
Core records include the element, original site label, orbital index, and
assignment ambiguity from the core provenance CSV. Additional quantum numbers
require a documented assignment. A molecular document's `gs` ID is local to
that document. ESA has independent paper-local state IDs.

The Properties tab includes 14 selectable datasets, including ground-state and excited-state absorption at both
S0 and optimized S1/S2 geometries, transition dipoles, and the 2023 FCI benchmark
of permanent dipole magnitudes. Filters select dataset, observable, molecule,
method/basis, and available gauge. Paired MSE, MAE, and RMSE match state, geometry,
observable, and gauge. ESA uses QR-CC3/d-aug-cc-pVTZ, ground-state absorption uses
LR-CC3/d-aug-cc-pVTZ, and FCI dipoles use exFCI at the selected basis. Reported
extrapolation-error estimates remain visible. Original source geometries can be
downloaded individually or as an archive. State details expose available
oscillator strengths and diagnostics from uniquely matched workbook rows. The
Properties selector also includes corrected two-photon absorption, Chrayteh
main-article basis-set and supplementary series, Sarkar reference-construction
and cross-code dipole comparisons. These are source-specific, with no inferred
canonical state match and no pooled statistics for source-only comparisons.
Two-photon flags and exclusions remain visible and are omitted from direct
comparison statistics. Separate multireference source tables in state details
preserve 4,111 verified numerical source variants, including alternative
active spaces and more precise historical results, without changing the
primary energy matrix.

For detailed workbook data, use the full build.

```bash
python -m pip install -r website/requirements.txt
python website/build.py --with-workbooks
```

This produces `data/QUESTDB-workbook-cells.zip` with every populated cell,
cached formula value, formula, number format, comment, and merged range from
the six QUEST workbooks. Formula caches reflect the saved spreadsheets.
The subset import matches the primary TBE-search block using a molecular alias,
multiplicity, symmetry, absorption/fluorescence scope, and corroborating AVTZ TBE.
Shifted table layouts, named molecular blocks, and labelled geometries are
read explicitly. Symmetry matching handles equivalent subscript/superscript
orders and prime notation. TM uses CC3/AVTZ as its
anchor. A unique match is required in both directions. Every linked measurement
retains its sheet, row, cell, and original value. Later method-benchmark blocks
are available in the complete cell archive. `data/workbook-reconciliation.json`
records unresolved rows and unsupported or unmatched sheets. At v1.4.0 no unresolved basis headers or unclassified assigned-row numeric cells remain. Explicitly excluded rows and unresolved scientific source assignments remain separately documented.

The molecular archive includes workbook measurements. Benchmark and state
details use `data/v2/<collection>-calculations.json` for the additional reviewed
energies selected from those measurements. Curated
values have priority for existing method/basis pairs. Complete component pairs
are averaged explicitly for energy comparisons, retaining both source cells.
Conflicting source values are listed in `data/workbook-energy-conflicts.json`.
Raw measurements and settings remain available in the molecular archive.
TD, TDA, BSE starting points and explicit frozen-core counts are distinguished.
TM and QC variants of SOS-ADC(2) retain separate labels. Unknown basis labels
remain explicit in the archive with `basis_status: unresolved` and a source label.
The basis-header inventory is part of the reconciliation report. Numeric source
diagnostics beside spatial-extent columns retain their original meaning and
are typed as source diagnostics. Calculation cells link to their workbook,
and benchmark CSVs include value provenance and any averaging derivation.
The published workflow performs the full build after validating reviewed data
corrections. The schema manifest records coverage and property counts.

Component pairs in radical tables can link to an existing averaged state when
their mean TBE agrees within the source's three-decimal rounding precision
and their mean RO-CC3/aug-cc-pVTZ energy independently agrees. The individual
measurements retain an explicit `component` field and both worksheet rows.
The match uses the component means for identification. Each exported value
keeps its individual source component. The report lists each successful
assignment, remaining conflicts, explicit source exclusions, and disagreements
between a JSON state's printed multiplicity and its `Spin` field.

The indacene worksheet explicitly excludes two mixed Ag states in cell D17.
Their source rows appear under `excluded_rows` in the reconciliation report.

State metadata corrections are checked against the subset XLSX files committed
in this repository using `python -P scripts/check_metadata_corrections.py`.
The dated ledger records the previous and corrected fields and source rows.
`data/state-id-aliases.json` maps identifiers derived from corrected labels
back to the historical identifiers, including affected repeated-label occurrences.
