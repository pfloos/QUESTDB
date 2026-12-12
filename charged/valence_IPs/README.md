## 🔍 Inner- and Outer-valence Ionization Potentials & Satellite Transitions

This directory contains one [v3 JSON file](../../docs/molecular-json-v3.md) per molecule.

Welcome to the data directory accompanying the study by [Marie and Loos](https://pubs.acs.org/10.1021/acs.jctc.4c00216), focusing on **valence ionization potentials (IPs)** and **satellite transitions** across a set of 23 representative molecules.

📁 This folder contains:
- **`JSON` files** for each molecule, compiling computational results.
- **Molecular geometries**, provided for completeness and reproducibility.

### 📊 What’s Inside Each `.json` File?

Each file includes:
- **Valence IPs** and **satellite transition energies** (in eV) computed at various levels of theory and with different basis sets.
- **Theoretical best estimates (TBEs)** along with uncertainty estimates based on high-level **FCI** calculations.
- **Spectral weights** associated with **Green's function quasiparticle energies**, helping assess the intensity of each excitation.

In total, the dataset includes:
- **58 valence ionization potentials**
- **42 satellite transition energies**

These data provide a comprehensive benchmark for charged excitations, spanning both inner- and outer-valence electronic structure features.

### Electronic states and dominant configurations

[`data/valence-state-metadata.json`](../../data/valence-state-metadata.json) binds
all 58 IP and 42 satellite array roots to the source state symmetry,
multiplicity, symmetry-root number (where printed), and dominant orbital
configuration. Each binding uses at least three identical FCI energies across
the four basis sets, is unique, and checks the source FCI vector against the
published article. Source array roots and electronic symmetry-root numbers
are separate fields; they are not interchangeable.

These descriptions are included in the website and the state-centric v3 molecular
JSON files and exports. Dominant configurations are annotations, rather than exact
wavefunctions. Printed source inconsistencies and eight source/repository
reference differences are recorded explicitly. Existing numerical data and
uncertainties have not been replaced by paper values. The [12 December 2026
release decision](../../data/audits/valence-state-metadata-2026-12-09.md)
retains the repository values (including the repository-only H₂S satellite)
and preserves explicit flags for the six unresolved charged-state label issues.

The metadata importer takes the arXiv v2 HTML (machine-readable formula labels)
and the published article HTML (independent FCI vector check):

```bash
python -P scripts/import_valence_state_metadata.py arxiv.html published.html
```
