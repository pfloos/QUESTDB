# ⚡ Charged Excitations of the QUEST Database

This directory contains the maintained [state-centric molecular JSON v3 files](../docs/molecular-json-v3.md), their provenance, benchmark geometries and documentation.

📌 At this stage, the dataset includes **electron-removal processes** (i.e., ionization potentials). Future updates aim to incorporate **electron-addition transitions** (e.g., electron affinities).

## 📊 Data Overview

| Subset | Molecules | Reference transitions | Removal process | Reference basis |
|--------|----------:|----------------------:|-----------------|-----------------|
| **Valence IPs** | 23 | 58 | One electron; inner- and outer-valence ionization | aug-cc-pVTZ |
| **Valence satellites** | 21 | 42 | One electron; satellite states | aug-cc-pVTZ |
| **Core IPs** | 43 | 84 | One electron; selected core sites | aug-cc-pCVTZ |
| **Singlet DIPs** | 23 | 23 | Two electrons; singlet final states | aug-cc-pVTZ |
| **Triplet DIPs** | 23 | 23 | Two electrons; triplet final states | aug-cc-pVTZ |
| **Total** | **51 unique** | **230** | One- and two-electron removal | Collection-dependent |

Counts refer to distinct transitions with finite selected-CI reference energies at the listed basis. Core references use the core-valence separation (CVS) approximation. The total of 51 molecules is the union across the canonical species in the geometry registry; molecules shared by several subsets are counted once. All energies are in eV.

Valence IPs and satellites are displayed to three decimal places in eV,
and core IPs to two, following their reference papers. The JSON `value`
fields retain the stored precision.

Additional basis sets are available with collection-dependent coverage. In particular, aug-cc-pVQZ provides 56 valence IPs and 35 satellites, while aug-cc-pCVQZ provides 34 core IPs. The [website explorer and benchmark](https://pfloos.github.io/QUESTDB/) expose the method and basis coverage of each collection.

---

## 📂 Contents

### [Valence molecular JSON](valence_IPs/)
**Inner- and Outer-Valence Ionization Potentials & Satellite Transitions**  
Based on the study by [Marie and Loos (2024)](https://pubs.acs.org/10.1021/acs.jctc.4c00216), this dataset focuses on:
- **58 valence ionization potentials**
- **42 satellite transition energies**
  
Each molecule’s `.json` file contains:
- Energies computed with a variety of high-level **Green's function** and **wavefunction methods**
- **Spectral weights** for quasiparticle and satellite states
- **TBEs** and **FCI-based uncertainties**
- **Geometries** provided for reproducibility

> 🧪 Ideal for benchmarking **inner- and outer-valence IPs** and validating many-body methods like GW, GF2 and IP-EOM-CC methods.

---

### [Core molecular JSON](core_IPs/)
**Core Ionization Potentials**  
Based on the study by [Marie, Burth and Loos (2026)](https://doi.org/10.1021/acs.jctc.6c00713), this dataset provides high-quality reference data for core-level ionization potentials. This new collection is intended to support benchmarking of methods that target deep core electrons and core spectroscopies (XPS-like transitions).

The core collection provides:
- Per-molecule `.json` files containing core-ionization energies (vertical) for selected atoms/sites in each molecule
- FCI reference values are obtained in the core-valence separation (CVS) approximation.
- Method-specific results from high-level approaches (ΔSCF, EOM-CC variants, Green's function and related many-body approaches) and notes on convergence/uncertainty
- Geometries and computational details necessary for reproducibility

The core-IP JSON files use `G0W0@PBEh` for the published one-shot GW values
(previously labeled `GW`). The QuAcK core-IP benchmark adds `G0W0@HF`,
`evGW@HF`, and `qsGW` for the same 84 targets. All values are in eV.
The new calculations use an RHF starting point, aug-cc-pCVTZ for non-hydrogen
atoms, aug-cc-pVTZ for hydrogen, full RPA screening, and no frozen core.
The self-consistent GW methods `evGW@HF` and `qsGW` use SRG with flow parameter `s = 500`.

The [GF2 core-IP benchmark](core_IPs/README.md#gf2-core-ip-benchmark) adds `GF2@HF`, `evGF2@HF`, and `qsGF2` for the same 84 targets at aug-cc-pCVTZ. The `evGF2@HF` and `qsGF2` data use SRG regularization with flow parameter **`s = 1`**.

For equivalent atoms, the tabulated value follows the benchmark's selected core
orbital. The orbital mapping flagged N₂, F₂, C₂H₂, C₂H₄, CO₂, N₂CH₂, P₂, and Cl₂
because equivalent sites could not be distinguished by their orbital populations.

> 🧭 This dataset complements the valence IPs and DIPs sets and is especially useful to evaluate methods for core-level spectroscopy and to test basis-set and relativistic effects.

---

### [Double-ionization molecular JSON](DIPs/)
**Valence Double Ionization Potentials (DIPs)**  
From [Marie *et al.* (2025)](https://doi.org/10.1063/5.0250155), this set includes:
- **Singlet and triplet DIPs** for 23 molecules
- All computed using the **aug-cc-pVTZ** basis

Each `.json` file contains reference and calculated double-ionization energies, including the pp-BSE benchmarks; see the [DIP README](DIPs/README.md) for the published erratum.

> 🧬 Complements the valence IP dataset with challenging **two-electron removal** benchmarks.

---

## 📈 Purpose

These datasets support:

- Development and benchmarking of electronic-structure methods (Green’s functions, EOM, CI, etc.).
- Assessment of electron correlation, satellite states and multielectron processes.
- Construction of machine-learning datasets and comparisons across valence, core and double ionization regimes.

The [valence source audit](../data/audits/valence-state-metadata-2026-12-09.md) documents the author-approved retention of repository references and the unresolved state-label flags. Two unidentified core-IP energies are [archived without inferred assignments](../data/audits/core-ip-unassigned-output.json).
