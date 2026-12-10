# Chrayteh main-article property audit

The [published article](https://pfloos.github.io/WEB_LOOS/pub/95.pdf) (DOI
[10.1021/acs.jctc.0c01111](https://doi.org/10.1021/acs.jctc.0c01111)) reports
CC basis sequences, finite-basis TBEs, and CBS estimates for 13 molecules.
The [audit data](chrayteh-main-article-review.json) record 100 finite-basis TBEs,
99 CBS estimates with their printed uncertainties, and one unreported CBS
strength. The comparison locators refer to the exact repository revisions
listed in the JSON, including the Sarkar S6 and Chrayteh supplement review
branches.

## Comparison with database sources

| Comparison | Checked | Equal at printed precision |
| --- | ---: | ---: |
| Sarkar primary tables at aug-cc-pVTZ, including 90 finite-basis TBEs | 276 | 272 |
| Sarkar water basis-set and orbital-relaxation tables S20–S22 | 34 | 34 |
| Chrayteh S2 frozen-core values and comparable relaxed-geometry dipoles from S4–S6 | 86 | 86 |
| Total comparisons | 396 | 392 |

Matches use molecule, source symmetry and occurrence, basis, method,
observable, and geometry. Oscillator strengths compare in the length gauge,
and permanent dipoles use the orbital-relaxed values. All 90 matched
finite-basis TBEs agree. The counts are pairwise comparisons and can include
several source citations for the same numerical value. The following four
source differences remain distinct.

| Molecule and observable | Method | Chrayteh | Sarkar |
| --- | --- | ---: | ---: |
| Water A₁ oscillator strength | LR-CCSD | 0.098 | 0.099 |
| Hydrogen sulfide B₁ vertical energy (eV) | CCSD | 6.295 | 6.294 |
| Ethylene B₁ᵤ oscillator strength | LR-CCSD | 0.362 | 0.361 |
| Formaldehyde second A₁ oscillator strength | LR-CCSD | 0.139 | 0.140 |

The four differences are all at aug-cc-pVTZ. The thioformaldehyde B₂
Rydberg row remains outside the Sarkar cross-reference because the candidate
Sarkar row is labelled B₁. Tables S3 and S7 report energies at excited-state
geometries. These energies do not overlap with the ground-geometry energies
in the main tables. The basis-series comparison covers overlapping settings
only. The unpaired basis-series entries remain outside the audit. The
disputed Sarkar S20 aug-cc-pV5Z values were outside the matched basis series.

## CBS estimates that need review

| State and property | Published table | Published prose |
| --- | ---: | ---: |
| Thioformaldehyde A₂ dipole at GS geometry (D) | 0.088 ± 0.01 | 0.88 ± 0.01 |
| Thioformaldehyde A₂ dipole at ES geometry (D) | 0.089 ± 0.01 | 0.89 ± 0.01 |
| Hydrogen sulfide A₂ dipole (D) | 0.72 ± 0.01 | 0.72 ± 0.02 |

The thioformaldehyde basis-series dipoles and the prose support a decimal
error in Table 9. Table 3 and the hydrogen sulfide discussion agree on the
central value and differ on the uncertainty. The JSON preserves both
reports. Table 6's missing N₂ oscillator strength and its two tentative
CBS extrapolations are marked explicitly. The audit makes no benchmark
substitutions.
