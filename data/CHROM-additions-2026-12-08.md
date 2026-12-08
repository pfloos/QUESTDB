# CHROM additions (8 December 2026)

The following unpublished results were supplied in `QUEST-All.xlsx` and
`QUEST-Chrom.xlsx`, with geometries in `QUEST-Geom.tex`.

| System | Formula | Singlets | Triplets | Total | Geometry |
|---|---|---:|---:|---:|---|
| Dithiophthalimide | C8H5NS2 | 9 | 5 | 14 | Available |
| Indigo (Model) | C8H6N2O2 | 4 | 4 | 8 | Available |
| Selenoindigo (Model) | C8H4O2Se2 | 4 | 4 | 8 | Corrected coordinates pending |
| Thioindigo (Model) | C8H4O2S2 | 4 | 4 | 8 | Available |
| Xanthone | C13H8O2 | 3 | 4 | 7 | Available |
| Total | | 24 | 21 | 45 | Four new structures |

CHROM now contains **23 systems and 203 transitions**. The complete neutral
database contains **1,534 transitions**. All 45 new TBEs use **aug-cc-pVTZ**.
The JSON files retain the computational labels on properties, including
CC3/aug-cc-pVDZ single-excitation percentages and LR-CCSD/aug-cc-pVTZ oscillator
strengths. Missing results and safety classifications remain unassigned.

The new JSON records are marked `"Reference": "Unpublished"`. They must not be
attributed to the earlier CHROM publication by default.

## Source reconciliation

All 45 TBEs agree between the supplied aggregate and detailed spreadsheets.
The following metadata corrections were approved by Pierre-François Loos:

- Thioindigo (Model), first `^1B_u` state: `Spin` is **1**, not 3.
- Selenoindigo (Model), `^3A_u` state: `Size` is **12**, not 13.
- The `CCSD/6-31+G(s)` headers for Indigo (Model), Thioindigo (Model), and
  Xanthone are corrected to **CCSD/6-31+G(d)**.

Seven explicitly reported CC3/aug-cc-pVTZ singlet energies, omitted from the
aggregate sheet, are copied from the detailed Selenoindigo (Model) and Xanthone
worksheets into the aggregate and JSON files. No missing energies are estimated.
Repeated analysis columns in the supplied aggregate workbook are retained in
the spreadsheet, but are not interpreted as additional calculated energies in
the JSON files. Existing records and earlier reviewed TBE corrections are retained.

## Geometries and downloads

The four available geometries were optimized at **CCSD(T)(FC)/cc-pVTZ**.
Their source coordinates are retained in bohr in the TeX document, and
converted once to angstrom for the canonical XYZ files using
1 bohr = 0.529177210903 angstrom. The four new coordinate pages are appended
to the existing geometry PDF, preserving its original pages and bookmarks.

The supplied Selenoindigo block is identical to Thioindigo and contains sulfur.
It is **not imported**. `geometries/registry.json` records its pending status
under `pendingSpecies`, separately from the available geometries. When the
correct coordinates arrive, add the canonical XYZ and geometry entry and remove
the corresponding `pendingSpecies` entry. The website build checks that a
species cannot have both available and pending geometry registrations.

All 203 CHROM transitions are available in the website explorer and benchmark.
The CHROM benchmark ZIP contains **195 ready-to-run states and 22 geometries**.
Its separate `geometry-pending.csv` preserves the eight Selenoindigo references
and source links until a reproducible geometry can be included. Geometry ZIP
archives contain only validated, available structures.
