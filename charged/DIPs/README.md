## 💥 Double Ionization Potentials (DIPs)

This directory contains one [v3 JSON file](../../docs/molecular-json-v3.md) per molecule.

The data are from [Marie *et al.*](https://doi.org/10.1063/5.0250155) on **singlet and triplet valence double ionization potentials (DIPs)** for a set of 23 small molecules, computed using the **aug-cc-pVTZ** basis set.

📌 These molecules are the same as those studied in the [benchmark on valence IPs and satellite transitions](https://pubs.acs.org/10.1021/acs.jctc.4c00216), ensuring a consistent and complementary dataset.

🧬 The molecular **geometries** are shared with the valence-IP benchmark. Method-specific settings and reference construction are recorded in the molecular JSON; the two-electron removal calculations have their own published methodology.

This dataset provides a valuable reference for the accurate prediction of **valence DIPs** in both singlet and triplet spin states.

## Published correction to dynamic pp-BSE results

The 46 `TDA dynBSE@GW` singlet/triplet energies now follow Table I of the
[2026 erratum](https://doi.org/10.1063/5.0315355), which supersedes the
corresponding results in the original article. The selected-CI references
and the other method results are unchanged.

Each corrected method block records its source, the erratum's
`eta_hartree = 0.1`, and the published dynamic-correction renormalization
factors in `dynamic_correction_factors`. These factors belong to the
two-particle dynamic correction; they are not one-particle quasiparticle
residues. The original paper's computational-details paragraph states
eta = 0.05 Hartree; the settings associated with the corrected table are
recorded explicitly.

The [correction ledger](dynamic_ppbse_erratum_2026.csv) gives all previous
and corrected energies, the factors and the table/DOI provenance.
