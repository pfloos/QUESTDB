# Core Ionization Potentials

This directory contains one [v3 JSON file](../../docs/molecular-json-v3.md) per molecule.

## GF2 core-IP benchmark

The molecular JSON files include `GF2@HF`, `evGF2@HF`, and `qsGF2` core ionization energies at aug-cc-pCVTZ for all 84 CVS core targets. `GF2@HF` is the single-shot HF-based calculation. The `evGF2@HF` and `qsGF2` results use similarity renormalization group (SRG) regularization with flow parameter **`s = 1`**.

The JSON entries preserve the supplied energy precision and include the reported `Z` for `GF2@HF` and `evGF2@HF`. The qsGF2 self-energy derivative diagnostic is recorded only in the provenance table.

- [Per-target results and provenance](gf2_provenance.csv), including the CVS-FCI reference, orbital assignment, convergence status, and qsGF2 diagnostic.
- [Benchmark statistics](gf2_statistics.csv), reported against the same CVS-FCI references as the core-IP dataset.

On the [QUESTDB website](https://pfloos.github.io/QUESTDB/#benchmark), choose **Core ionizations** and **Select GF2 methods**.

<!-- GW residues added 2026-11-09 -->

## GW quasiparticle energies and renormalization factors

For the 84 CVS core targets, each available `G0W0@PBEh`, `G0W0@HF`,
and `evGW@HF` result has an explicit basis and an energy in eV.
The dimensionless residue is stored in `quasiparticle_weight`. The PBEh
quasiparticle residues were transcribed from Tables S1--S2 of the SI for
A. Marie, L. Burth, and P.-F. Loos, *J. Chem. Theory Comput.* **22**,
6609 (2026), DOI: https://doi.org/10.1021/acs.jctc.6c00713 .
SI: https://antoine-marie.github.io/manuscript/15_Quest_coreIP_SI.pdf .
PBEh `Z` values have the two-decimal precision reported in the SI. Its
published IP energies and the corrected CH3NC site labels are preserved.

The `G0W0@HF` and `evGW@HF` residues come from the core-IP QuAcK
calculations used in the 2026 benchmark (84 matching states, aug-cc-pCVTZ).
The qsGW calculations also produced self-energy derivative diagnostics,
but these are not residues of the auxiliary static qsGW Green's function.
Therefore, qsGW `Z` values are **not reported in the molecular JSON files**;
the separately labeled `qsGW_Z_diagnostic` column is retained in
`gw_z_provenance.csv` for reproducibility. The qsGW IPs are unchanged.
The full computational settings and orbital-assignment caveats are given
in the [charged data guide](../README.md). In particular, the published PBEh starting point
uses 45% exchange for second-row and 70% for third-row core IPs.

The `gw_z_provenance.csv` file in this directory provides the 84 source
records, the higher-precision calculated GW energies, site-mapping
metadata, three GW residues, and the separate qsGW self-energy derivative
diagnostic. The provenance CSV provides the reported calculation and assignment metadata.

## Structured target descriptions

The state-centric v3 molecular files and exports group all core sites of a molecule in one
file, with each historical source path and stable state ID. Each target explicitly records the ionized element, atomic `1s`
character, original site label, mapped benchmark-geometry site, HF molecular
orbital index, and assignment-ambiguity flag. Atomic orbital character is
separate from the HF molecular orbital index; a delocalized or ambiguous
site assignment is not silently made unique.

The published `G0W0@PBEh` settings are explicit in the structured results:
45% exact exchange for C/N/O/F, 70% for Si/P/S/Cl, zero broadening, and a
nonlinear quasiparticle-equation solution. The separate GF2 flow parameter
`s = 1` and GW flow parameter `s = 500` remain attached to their respective
methods. Existing numerical data are unchanged.

The collection contains 84 reference transitions across 43 molecule files. Core IPs are displayed to two decimal places in eV, without changing stored precision. The [unassigned output](../../data/audits/core-ip-unassigned-output.json) is archived separately because its molecule, site and method are not known.
