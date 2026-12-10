# Two-photon method comparison audit

The audit compares each method to Q-CC3/aug-cc-pVDZ using the strength
convention defined by [Naim et al.](https://hal.science/hal-05221765/document).
The [corrected supplement](https://doi.org/10.1021/acs.jctc.6c01763.s001)
supplies the method values and the published S8–S10 statistics. These
statistics use the strength differences in atomic units and the percentage
errors relative to Q-CC3. The audit uses sample standard deviations and
squared Pearson correlations. The corrected TD-DFT values use velocity
gauge. No experimental degeneracy multiplier is applied.

`python -P scripts/audit_two_photon_comparisons.py` reproduces the JSON that
the site publishes. Each reconstructed pair includes its source row and
column, and each unmatched row has its exclusion reason. The reconstruction
uses the source's method-specific flags and the explicitly marked pyridine
and pyrimidine sums. The following assignments also affect reproduction.

- **Ethylene.** The reconstruction uses the main-table 1B₁g reference for
  the supplement's 1B₂g row. The same row position, excitation energy, and
  statistical reconstruction support the pairing. It remains an inferred
  label equivalence.
- **Pyrrole.** The TD-DFT tables contain a single B₁ row, whereas there are
  two B₁ Q-CC3 references. Comparing to their sum (16.5 + 32.1 = 48.6 a.u.)
  reproduces the Rydberg and overall statistics. The corresponding sum is
  inferred from the statistics and is not marked explicitly in S7.
- **Thiophene.** The 1B₁ reference is 4.5 a.u. in aug-cc-pVTZ and 2.8 a.u.
  in aug-cc-pVDZ. Including the printed Table 2 row reproduces the published
  counts and statistics despite the stated 3 a.u. threshold.
- **Subgroup assignments.** The published counts and averages are reproduced
  by treating the pyridine sum as Rydberg and the pyrimidine sum as valence.
  The conservative comparison leaves the marked sums in the overall
  statistics and outside those subgroups. It also excludes the ethylene
  pairing and the below-threshold thiophene row, and uses the individual
  pyrrole 1B₁ reference.

All 27 sample counts match. Across the method and state groups, the
reconstructed MAEs differ by at most 0.051 a.u., and the MAPEs differ by
at most 0.23 percentage points. The figures use the printed precision.

The MAX+ and MAX− labels in S8–S10 are reversed relative to the article's
equations and the method-minus-reference convention used for MSE. All 54
printed extrema agree with the opposite labelled extrema within 0.1 a.u.
For example, the Q-CCSD overall errors range from −117.0 to +30.6 a.u.,
whereas S8 prints 117.0 under MAX+ and 30.5 under MAX−. The downloadable
audit retains the published headings alongside the recomputed values.
