# One-photon oscillator strengths

## MAIN workbook coverage

At `f3574c2`, all 316 `f=…` cells under `LR-CC3/AVTZ` in
[`QUEST-Main.xlsx`](../xlsx/QUEST-Main.xlsx) are present in the MAIN molecular
JSON with the same numeric value and workbook cell locator. These cells span
97 sheets and include 46 zeros. There are 315 transitions with both workbook
and historical JSON values. Of these, 308 agree exactly and seven differ. One
transition has a workbook value only and three have historical JSON values only.
The maintained molecular files, download archive, and state details combine
the 308 exact repeats. Their `additional_sources` entries preserve the workbook
locators alongside the historical citations. The seven differing cases retain
both values.

## Molecular property audit across collections

All 277 molecular files were compared on the attached state or transition,
observable, method, basis, units, value and calculation metadata. The
migration coalesced 1,562 matching historical/workbook pairs.

| Collection | Oscillator strength | Single-excitation percentage |
| --- | ---: | ---: |
| MAIN | 308 | 893 |
| BIO | 35 | 55 |
| CHROM | 68 | 203 |

Eleven RAD source diagnostics with equal printed values have distinct workbook
cells. They remain independently traceable pending review of the calculation
and component context. The comparison covers molecular property arrays. The
standalone paper transcriptions preserve independent reported measurements.

| Worksheet and cell | Historical JSON | Workbook |
| --- | ---: | ---: |
| BH V4 | 0.048 | 0.049 |
| Chlorobenzene K6 | 0.0044 | 0.0807 |
| Chlorobenzene K7 | 0.0036 | 0.0044 |
| Cyclopentadiene Q9 | 0.010 | 0.001 |
| Furan Q9 | 0.0083 | 0.008 |
| Nitrous oxide X7 | 0.514 | 0.541 |
| Pyridazine N6 | 0.016 | 0.017 |

## Cross-study overlap and zeros

The Sarkar oscillator-strength benchmark consists of 34 ground-state
transitions at aug-cc-pVTZ, with length-gauge theoretical best estimates.
The corrected Širůček ground-state absorption supplement contains 71 transitions
and a wider basis series. Published geometries share eight canonical IDs.
Sarkar Table S6 and the corrected Širůček LR-CC3/aug-cc-pVTZ energies corroborate
ten common states, supported by symmetry and orbital character where available.
The [review records](one-photon-review.json) identify the exact source records.
For these states, 90 of 100 comparable strengths agree at the tabulated precision.
The ten differing values include eight ISR-ADC(2) length-gauge values, the
Diazirine B1 LR-CC3 velocity-gauge value (0.002 vs 0.003), and the Formaldehyde
first B2 LR-CC2 velocity-gauge value (0.021 vs 0.020). These remain independently
reported.

The molecular JSON links both sources for nine of these transitions. The
assignments agree on canonical ground geometry, electronic symmetry, orbital
character, and CC3/aug-cc-pVTZ energy at the available precision. Sarkar S3
identifies diazirine A1 as n→3p, consistent with the QUEST character and the
8.037 eV CC3/aug-cc-pVTZ energy in both S6 and QUEST. The Sarkar energy, dipole,
and strength records now link to that QUEST state. The Širůček label gives
valence π→π*, so its state assignment remains open. Water also links
the A1 oscillator strengths and the ground-state and three excited-state
dipole records. The water assignments use the symmetries and CC3 energies in
Sarkar Table S6. Each link resolves to a standalone property record.

For the corrected ground-state absorption data, 1,009 reported zeros on 26
transitions were excluded from publication. The source geometries verify the
relevant symmetries. The reviewed channels are A1 to A2 in C2v, same inversion
parity in centrosymmetric molecules, and A1g to E2u in D6h benzene. For C2v,
the two perpendicular mirror planes were checked on the published coordinates;
for the parity tests, inversion was checked. The benzene coordinates also have
the necessary sixfold rotation. The selection rule uses the Cartesian dipole
components, as summarized by [Newcastle University](https://www.staff.ncl.ac.uk/j.p.goss/symmetry/Dipole.html).
The filters apply to exact numeric zeros only. Diazirine B2 is allowed in C2v,
so its printed zeros remain represented. The MAIN workbook zeros were kept
because none was established here to be an exact symmetry zero.

## 2021 reference construction and excitation energies

The [Sarkar supplement](https://doi.org/10.1021/acs.jctc.0c01228.s001) includes
reference-construction results for CF2, cyclopropene, diazirine, diazomethane and
ketene (S1–S5), vertical excitation energies for state assignment (S6),
additional dipole and software comparisons (S8, S16), and water basis studies
through aug-cc-pV5Z (S18–S22).

Table S6 is available in Properties with all 552 energies, covering 46 states
across 18 molecules. Reference comparisons use the theoretical best estimates
from S6. The S1–S5 coupled-cluster and TBE blocks account for 453 populated
cells. Of these, 126 point to exact repeats already in the benchmark tables,
317 retain their own printed values, and 10 are CBS estimates with reported
uncertainties. The 317 values include these three source differences.

| Observable and state | Reference construction | Primary table |
| --- | ---: | ---: |
| Cyclopropene B₂ CCSD excitation energy | S2, 6.857 eV | S6, 6.856 eV |
| Diazirine B₁ CCSD excitation energy | S3, 4.185 eV | S6, 4.184 eV |
| Ketene B₁ orbital-relaxed CCSD dipole | S5, −0.865 D | S14, −0.960 D |

All three comparisons use aug-cc-pVTZ.

## Group CASPT2 comparisons (S2, S4 and S5)

The authors' additional CASPT2/aug-cc-pVTZ calculations are included in the
reference-construction download. The six rows comprise 16 excitation energies
and 22 signed dipoles, with the original blanks. The two IPEA variants use
0.25 and 0.0 hartree, with a level shift of 0.3 hartree and the RS2 contraction
in MOLPRO 2019 (main article, Section 3.2). Each populated cell points to its
active-space and state-averaging footnote. The CASPT2 dipole response is
unspecified. All literature and experimental comparison rows are excluded.

The S5 second A₂ energy and dipole cells refer to footnote e, which describes
a (4e,4o) space averaged over one singlet A₁ and two singlet B₁ states.
The archive records the source symmetry conflict for both IPEA variants.
The QUEST multireference tables for cyclopropene, diazomethane and ketene
use different reference spaces. Their energies remain independent of these
property-study values.

## Water basis studies

The build now imports all 138 populated oscillator-strength cells from Table
S18. It attaches S18 citations to 36 equal aug-cc-pVTZ entries in the primary
benchmark and 12 equal aug-cc-pVDZ/aug-cc-pVQZ entries in the corrected Širůček
ground-absorption set. This adds 90 distinct values across the two studies,
including 30 aug-cc-pV5Z values. For example, the LR-CC3 length-gauge strength
of the water B1 state is 0.055 at aug-cc-pVTZ and 0.052 at aug-cc-pV5Z.

Tables S19–S22 add 16 distinct strengths across Sarkar and Širůček and 81 signed
excited-state dipoles to the Sarkar data. Equal values share citations. The
published values include derived dipole magnitudes. The S21 OU–OR differences
are retained in the table transcription. The two one-unit differences in the
last printed decimal remain visible as alternatives to the primary values.

| Water observable, aug-cc-pVTZ | Primary table | Basis-study table |
| --- | ---: | ---: |
| A1 LR-CCSD strength, length gauge | S10, 0.099 | S20, 0.098 |
| A2 LR-CC2 dipole, orbital-unrelaxed | S14, −1.265 D | S21, −1.264 D |

The text preceding Table S20 says that LR-CCSDT/aug-cc-pV5Z values were unavailable.
Its B1 and A1 rows print 0.052 and 0.092. The transcription retains those cells
with an explicit review status and keeps them outside primary benchmark
comparisons pending confirmation. Both printed strengths are available in the
water basis-study download. Using them as the reference independently
reproduces all five aug-cc-pV5Z relative mean errors reported in Section S6.3.

| Method | Recomputed error (%) | Published (%) |
| --- | ---: | ---: |
| LR-CCSD | −2.592 | −3 |
| LR-CC2 | +2.341 | +2 |
| LR-ADC(2) | −12.584 | −13 |
| TD-B3LYP | −16.513 | −17 |
| TD-M06-2X | −18.855 | −19 |

This establishes internal numerical consistency. The original CCSDT output
would resolve the contradictory statement about the availability of these
calculations. The footnotes to S4 and S5 flag oscillator-strength misprints
in an earlier reference. The literature values remain outside the
reference-construction archive.


## Canonical property state crosswalk

The [crosswalk](property-state-crosswalk.json) reviews all 207 records in
Sarkar S6, the associated ground- and excited-state dipole and strength
datasets, and the corrected Širůček ground-geometry absorption dataset.
The 200 confirmed links cover 32 MAIN molecules. The previous 26 links
remain in place, and 174 links are added.

| Source dataset | Linked | Unresolved |
| --- | ---: | ---: |
| Sarkar S6 excitation energies | 45 | 1 |
| Sarkar oscillator strengths | 33 | 1 |
| Sarkar ground-state dipoles | 16 | 0 |
| Sarkar excited-state dipoles | 39 | 1 |
| Corrected Širůček ground-geometry absorption | 67 | 4 |

The match uses the verified canonical geometry, singlet symmetry, a unique
CC3/aug-cc-pVTZ energy match within 0.001 eV and at least one corroborating
method at the same basis. Explicit orbital character is checked when
available. The source labels and individual energy comparisons are retained.
The Sarkar strengths and excited-state dipoles follow the corresponding S6
symmetry and source occurrence. Ground-state dipoles link to the unique
molecular ground state at the source geometry. Numerical measurements stay
in their original dataset; each molecular JSON references the source record.

The unresolved cases are thioformaldehyde B₁ (S6, strength, and dipole
records), the two ammonia A₂ labels, the conflicting diazirine A₁ orbital
character, and the second butadiene B_g state, whose CC3/aug-cc-pVTZ
energy lacks corroboration. The ketene A₂ CC2 energy differs by 0.300 eV,
and the first cyclopentadiene A₂ CC2 energy by 0.010 eV. Other matched
methods corroborate these state assignments; both original values remain.

Five additional common Sarkar/Širůček state assignments are identified.
The two nondegenerate CO Σ⁺ ISR-ADC(2)/aug-cc-pVTZ length-gauge values
(0.026 and 0.214) are published once with both source citations. The
two CO Π states retain separate strengths because their source conventions
differ for degenerate components. The silylidene B₂ values of 0.039 and
0.038 also remain distinct.

## Additional canonical state review

The three thioformaldehyde records labelled B1 in Sarkar are linked to the
canonical B2 state using exact CC2, CCSD and CC3 aug-cc-pVTZ energies; the
source label remains unchanged. Two ammonia A2 source labels correspond to
canonical A1 states by the same independent energy checks, and diazirine A1
shares all three energies despite the conflicting character description.
The butadiene 2Bg row has no corroborating candidate and remains unresolved.
The FCI archive links all 26 state records and 15 vertical transitions using
canonical geometries, singlet identity and unique energy corroboration across
multiple correlated methods and bases. No numerical arrays are duplicated.
