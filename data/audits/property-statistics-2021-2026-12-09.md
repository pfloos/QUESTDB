# 2021 property benchmark: statistical conventions

The imported values reproduce independently published checks. Dipoles with a single nonzero component retain their signs in the SI coordinate frame; HCF and nitroxyl report magnitudes. Magnitudes derived from source components are stored as a separate observable.

The main article, Section 4.5, states that its signed statistical analysis uses dipole norms. For the three checked methods below, Table S17 MSE is reproduced from norm differences, whereas its MAE is reproduced from differences of the original source values. These are distinct conventions; the website computes all metrics consistently from the selected observable. No change to a source value or inference of a paper correction is made.

| Method | Orbital response | Source-value MSE / D | Source-value MAE / D | Norm MSE / D | Norm MAE / D | Published S17 MSE / D | Published S17 MAE / D |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR-CCSD | relaxed | 0.059 | 0.137 | -0.010 | 0.134 | -0.010 | 0.137 |
| ISR-ADC(3/2) | — | -0.032 | 0.189 | 0.030 | 0.162 | 0.030 | 0.189 |
| TDDFT/B3LYP | — | 0.198 | 0.780 | 0.624 | 0.758 | 0.624 | 0.780 |

Each calculation above includes all 40 states. Do not mix this scope with the smaller state-mixing-filtered sets in the main article. The website displays the number of matched references.

Independent length-gauge oscillator-strength MSE/MAE values from Table S13 are also reproduced across all 34 transitions for LR-CC3, LR-CCSD, and ISR-ADC(3/2). The length-gauge TBE is the published reference for comparisons in every gauge; its basis remains aug-cc-pVTZ.

The source geometry heading “Ethylene (C2H2)” in Section S7.9 is retained in provenance. Its atom list contains two carbon and four hydrogen atoms and matches canonical ethylene. The database uses the coordinate composition, C2H4.

[Primary article](https://doi.org/10.1021/acs.jctc.0c01228) · [Supplement](https://doi.org/10.1021/acs.jctc.0c01228.s001) · [Import conventions](../properties/README.md).
