# Valence-state metadata review, 2026-12-09

All 100 source state descriptions are bound uniquely using at least three identical FCI energies across four bases. The numerical values were retained during this metadata review. Labels come from arXiv v2; every source FCI vector was checked against the published article.

## Reference differences retained under the approved release policy

These may include later repository calculations or transcription/rounding differences. The [repository import](https://github.com/pfloos/QUESTDB/commit/d672a2f2063499f8f8baebc46a1d4b12e868d531) postdates publication and already contains the repository values. It gives no calculation-level explanation for the differences. Both values remain in the comparison ledger. The H₂S aug-cc-pVQZ satellite is repository-only.

**Decision, 12 December 2026:** Pierre-François Loos approved retaining the repository reference values, including the repository-only H₂S satellite, as the curated QUESTDB values for v1.4.0. The published alternatives and their differences remain documented; this decision does not establish which original calculation produced the difference. The six unresolved charged-state label issues below are retained with explicit flags and distinct source identifiers; no physical root or configuration is inferred.

| Molecule file | Sector | Array root | Basis | Repository / eV | Published / eV |
| --- | --- | --- | --- | ---: | ---: |
| nh3.json | IP | 2 | aug-cc-pVQZ | 16.639 | 16.640 |
| nh3.json | Satellite | 1 | aug-cc-pVQZ | 24.062 | 24.061 |
| co.json | IP | 2 | aug-cc-pVQZ | 17.020 | 17.017 |
| co.json | IP | 3 | aug-cc-pVTZ | 19.638 | 19.637 |
| co.json | Satellite | 1 | aug-cc-pVTZ | 22.910 | 22.908 |
| bn.json | IP | 2 | aug-cc-pVQZ | 13.707 | 13.710 |
| h2s.json | Satellite | 3 | aug-cc-pVQZ | 21.468 | Not reported |
| ph3.json | Satellite | 1 | aug-cc-pVQZ | 18.998 | 18.997 |

## Printed labels reviewed

The printed configurations remain in source provenance. The displayed NH₃ and PH₃ configurations omit the inversion subscript for C₃ᵥ symmetry. CO and N₂ still have two duplicate printed symmetry/root labels each. The CS root is unreported, and the formaldehyde configuration requires the original assignment. Source sector and array root continue to distinguish states.

| Molecule file | Sector | Array root | Source label | Issue |
| --- | --- | --- | --- | --- |
| nh3.json | IP | 2 | `1~^{2}\mathrm{E}` / `(1e_{g})^{-1}` | Inversion subscript removed in the displayed C₃ᵥ configuration. |
| co.json | IP | 3 | `2~^{2}\Sigma^{+}` / `(4\sigma)^{-1}` | Printed symmetry/root label also identifies another state in this molecule; source sector and array root remain distinct. |
| n2.json | IP | 3 | `1~^{2}\Sigma_{u}^{+}` / `(2\sigma_{u})^{-1}` | Printed symmetry/root label also identifies another state in this molecule; source sector and array root remain distinct. |
| co.json | Satellite | 2 | `2~^{2}\Sigma^{+}` / `(1\pi)^{-1}(5\sigma)^{-1}(2\pi)^{1}` | Printed symmetry/root label also identifies another state in this molecule; source sector and array root remain distinct. |
| n2.json | Satellite | 2 | `1~^{2}\Sigma_{u}^{+}` / `(3\sigma_{g})^{-1}(3\pi_{u})^{-1}(4\pi_{g})^{1}` | Printed symmetry/root label also identifies another state in this molecule; source sector and array root remain distinct. |
| cs.json | IP | 3 | `~{}^{2}\Sigma^{+}` / `(6\sigma)^{-1}` | Source omits the symmetry-root number; no root number inferred from energy order. |
| ph3.json | IP | 2 | `1~^{2}\mathrm{E}` / `(2e_{g})^{-1}` | Inversion subscript removed in the displayed C₃ᵥ configuration. |
| ph3.json | Satellite | 1 | `2~^{2}\mathrm{E}` / `(5a_{1})^{-2}(4e_{g})^{1}` | Inversion subscript removed in the displayed C₃ᵥ configuration. |
| ch2o.json | Satellite | 1 | `2~^{2}\mathrm{B}_{1}` / `(2b_{2})^{-1}(2b_{1})^{1}` | Printed configuration changes the electron count by 0, rather than -1. Source label retained for author review; no missing hole inferred. |

[Machine-readable assignments and reference-difference ledger](../valence-state-metadata.json).
