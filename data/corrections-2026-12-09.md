# Reviewed corrections and source checks — 9 December 2026

## Dynamic pp-BSE double ionizations

All 46 singlet/triplet `TDA dynBSE@GW` energies in the 23 molecular
DIP JSON files now follow Table I of DOI
[10.1063/5.0315355](https://doi.org/10.1063/5.0315355).
The published dynamic-correction factors and eta = 0.1 Hartree are recorded
separately from one-particle quasiparticle residues.
The [ledger](../charged/DIPs/dynamic_ppbse_erratum_2026.csv) preserves
the prior values. Other methods and selected-CI references are unchanged.

## ESA correction

The [property-source registry](properties/sources.json) designates the
corrected supplement to DOI
[10.1021/acs.jctc.6c00505](https://doi.org/10.1021/acs.jctc.6c00505)
for the ESA import. The corrected primary numerical tables are now imported
in the standalone property datasets, with the original and corrected
publications distinguishable in provenance. Their complete integration into
the common molecular schema remains in the migration checklist.

## CuCl and CuH

All six CuCl and nine CuH second-table CASPT2/IPEA energies have unique
numerical matches in `QUEST-TM.xlsx`: CuCl J4:J9 and CuH K4:K12.
The CuH Word and spreadsheet rows have a different ordering.
The [cross-check](cas/CuCl-CuH-spreadsheet-crosscheck.json) records
the state labels, settings and exact matching cells.

This confirms existing spreadsheet results; it adds no states and changes
no spreadsheet values. Other columns/settings from those Word tables must
remain distinguishable during the full active-space import.

## ADC(2.5) precision

The 1,137 stored neutral `ADC(2.5)` values with matching parent energies
are written with three decimal places. Of these, 528 change numerically
under the agreed round-half-up rule; the rest retain their value, with
consistent formatting. Decimal averages are formed from the matching
`ADC(2)` and `ADC(3)` values before rounding, avoiding binary-float
artifacts at half-millielectronvolt ties.

Only stored ADC(2.5) entries are normalized; no missing averages or
U-ADC variants are introduced. All other fields, including reviewed TBEs,
are preserved. This commit normalizes JSON; source workbook formulas
retain their original precision.
