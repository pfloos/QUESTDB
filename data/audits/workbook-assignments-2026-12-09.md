# Detailed-workbook assignment review, 9 December 2026

The repository subset spreadsheets were confirmed as authoritative on
9 December 2026. All seven assignment conflicts below and the 20 label/Spin
conflicts have been reconciled. The corrections cover 23 distinct state
records and are recorded in [the correction ledger](metadata-corrections-2026-12-09.json).
Historical state IDs are retained through [explicit mappings](../state-id-aliases.json).
The master workbook includes the same metadata and recalculated RAD spin counts.
The following sections preserve the initial audit findings.


The review used the curated data at revision `2aba43c` and the six QUEST
workbooks. The updated importer links 1,543 primary worksheet rows to 1,527
of the 1,534 neutral states, yielding 23,004 measurements. All 1,413 previously
linked states pass the expanded matching rules. All five formerly unmatched
sheets have explicit molecular mappings.

Of the original 112 flagged rows, 106 are cleared. Six original rows and one
additional carbon-dimer row have unresolved scientific metadata conflicts.
Two additional indacene rows are explicitly excluded by their source notes.
The report also identifies 20 printed-label versus Spin-field disagreements.
Four of those 20 are the unresolved N2+ rows.

## Importer corrections

- Recognize state columns shifted by molecular or geometry block columns.
- Recognize Singlet/Planar, Singlet/Twisted and Singlet [F] headers.
- Retain the identity of the molecule when C2h or D2h labels describe geometry.
- Match equivalent prime notation and equivalent orders of parity and sign
  in linear-molecule symmetry labels, preserving the distinction between + and -.
- Resolve the shortened Criegee-intermediate and thioformaldehyde-S-oxide names.
- Resolve separate carbon-dimer/trimer, streptocyanine and anti/syn-bimane blocks.
- End primary tables at their actual AVTZ benchmark headers, including headers
  in the second column.
- Link explicitly paired [1]/[2] radical components when their average TBE
  corroborates the curated reference within three-decimal source precision,
  with independent agreement of the average RO-CC3/aug-cc-pVTZ energy.
  Individual measurements retain their component labels, source rows and cells.

## Seven original assignment conflicts

Energies in this table identify the records and are in eV at aug-cc-pVTZ.
The source labels and values are retained in the reconciliation report.

| System | Subset worksheet row | Reference | Subset assignment | JSON assignment or Spin field |
| --- | --- | --- | --- | --- |
| Carbon dimer | QUEST-Main, Carbon dimer&trimer, 9 | 1.258 | Triplet Sigma_g^- | Triplet Sigma_g^+ |
| AlCH2 | QUEST-Rad, AlCH2, 18 | 4.703 | Quartet B2 | Quartet B1 |
| HOC | QUEST-Rad, HOC, 14 | 7.574 | Doublet A'' | Doublet A' |
| N2+ | QUEST-Rad, N2+, 8 | 6.655 | Quartet Sigma_u^+ | Printed quartet label, Spin = 2 |
| N2+ | QUEST-Rad, N2+, 9 | 8.017 | Quartet Delta_u | Printed quartet label, Spin = 2 |
| N2+ | QUEST-Rad, N2+, 10 | 8.926 | Quartet Sigma_u^- | Printed quartet Sigma_u^+, Spin = 2 |
| N2+ | QUEST-Rad, N2+, 11 | 8.976 | Quartet Pi_g | Printed quartet label, Spin = 2 |

Source and JSON energies agree for these records. Their metadata require
reconciliation before the corresponding workbook measurements can be assigned.
The N2+ worksheet and printed multiplicities both support Spin = 4.
Changing a state label also requires an explicit mapping for its previous
state ID, because current IDs incorporate the source label.

## Explicit indacene exclusions

The CHROM Indacene worksheet cell D17 states that the two highest singlet Ag
states are highly mixed, change nature across methods, and were removed from
the database. Primary rows 7 and 8, with source TBEs 3.712 and 3.735 eV,
are recorded as documented exclusions. Their complete cells remain available
in the workbook archive. The importer verifies that the exclusion note exists.

## Printed multiplicity versus Spin-field disagreements

For the following 16 states, the matched subset worksheet corroborates the
Spin field. Their printed state labels carry a different multiplicity.
Correcting these labels requires preserving the previous state IDs.

| JSON molecule | States | Finding |
| --- | --- | --- |
| MAIN/Benzonitrile | 4 | Printed singlets, Spin = 3 and worksheet triplets |
| MAIN/Nitrous_oxide | 4 | Printed singlets, Spin = 3 and worksheet triplets |
| MAIN/Tetrazine | 2 | One printed triplet with Spin = 1, and one printed singlet with Spin = 3. Worksheets corroborate Spin. |
| RAD/BH2 | 1 | Printed doublet, Spin = 4 and worksheet quartet |
| RAD/BO2 | 3 | Printed singlets, Spin = 2 and worksheet doublets |
| CHROM/Tolan | 2 | Printed singlets, Spin = 3 and worksheet triplets |

The other four disagreements are the N2+ cases listed above. The machine-readable
report lists all 20 exact labels, state IDs, reference energies, and matching
worksheet sources where available.

## Reproduction and checks

```bash
python -m pip install openpyxl==3.1.5
python -m unittest discover -s website -p test_workbooks.py
python website/build.py --with-workbooks
python scripts/check_reference_corrections.py
```

The full build emits `site/data/workbook-reconciliation.json`, containing every
successful assignment, unresolved case, documented exclusion, and label/Spin
conflict. GitHub Actions runs the matching regression tests and full build on
each push. Additional validation confirmed JSON-schema compliance and
byte-for-byte compatibility of the curated collection, molecule and geometry
exports. Raw-cell archive contents match the previous extraction.
