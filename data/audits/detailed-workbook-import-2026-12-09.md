# Detailed workbook import, 9 December 2026

The full importer assigns all 1,550 primary rows to 1,534 neutral states,
including explicitly paired radical components, and links 1,857 additional
benchmark rows. Two indacene states have explicit source exclusions.
The resulting molecular archive contains 56,357 source measurements and diagnostics.
Both primary and benchmark assignment reports contain zero unresolved rows.

The energy Benchmark and state-detail matrices gain 19,614 reviewed method/basis
calculations through lazy-loaded supplementary files. Source method and basis
labels, spreadsheet cells, component averaging, and explicit frozen-core counts
are retained. Main collection state IDs and curated values remain compatible.

The import distinguishes the wavefunction, TD-DFT, TDA, and BSE blocks. It retains
BSE starting points and the separate TM/QC SOS-ADC(2) implementations. ADZ and
ATZ are recognized as augmented correlation-consistent shorthand. Numerical
source diagnostics beside spatial-extent columns have an explicit diagnostic
observable and original value. Computational subgroup labels and orbital
assignments are also exported.

## Two spreadsheet header corrections

The Maleimide sheet in QUEST-Main.xlsx, A22, and the Naphthalimide sheet in
QUEST-Chrom.xlsx, A21, label triplet blocks as singlets. Their primary TBE-search
blocks identify the corresponding states as triplets. At least six independently
labelled method values corroborate every affected record. The two headers are
corrected to Triplet. Original labels, supporting rows, and source revision are
recorded in [the header correction ledger](workbook-header-corrections-2026-12-09.json).
Native workbook parts, styles, formulas, and other values pass preservation checks.

## Remaining interpretation work

Fourteen primary basis headers use malformed or ambiguous labels. The raw
values are included with a null standardized basis, their original basis label,
and `basis_status: unresolved`. Their source cells appear in the generated
reconciliation report. Basis interpretations have been requested from the author.

The build identifies 226 method/basis comparisons involving differing source
values, incomplete component pairs, or differences from curated values. These
include source settings that require further interpretation and source values
with different precision. Every affected measurement and source cell appears
in `data/workbook-energy-conflicts.json` in the published site. Existing curated
values take priority. Additional ambiguous combinations are available in the
molecular archive for review.

ADC(2.5) values are computed from the spreadsheet ADC(2) and ADC(3) parent cells
when both are available, followed by decimal half-up rounding to three places.
This avoids incorrect rounding from binary floating-point formula caches.

## Checks

The build runs assignment regression tests, validates the previously reviewed
state metadata against the committed subset workbooks, and checks reference
corrections and property imports. A JavaScript integration check exercises the
actual benchmark data conversion with every collection and the additional
workbook calculations, checking unique combinations, finite values, and coverage.
