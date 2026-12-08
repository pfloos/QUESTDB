# Reviewed TBE corrections (8 December 2026)

Source: the green selections in the **TBE disagreements** worksheet of `QUESTDB_data_audit_2026-12-02-DJ.xlsx`, supplied by Pierre-François Loos with corrections checked by Denis Jacquemin against the original sources.

All energies below are in eV. AVTZ denotes aug-cc-pVTZ and AVQZ denotes aug-cc-pVQZ. An aggregate location identifies the exact state when a molecule has multiple excitations with the same symmetry.

## Corrected JSON and aggregate references

| Molecule | State | Basis | Previous | Corrected | QUEST-All.xlsx location |
|---|---|---|---:|---:|---|
| Acrolein | `^1A''` | AVQZ | 6.697 | 6.687 | MAIN!O21 |
| Triazine | `^3A_2''` | AVTZ | 4.3344 | 4.334 | MAIN!L918 |
| Cyclopentadienone | `^3A_2` | AVQZ | 2.641 | 2.655 | MAIN!O282 |
| Pyrazine | `^1B_{3g}` | AVQZ | 8.0036 | 8.036 | MAIN!O718 |
| Dinitrogen | `^3\Pi_u` | AVQZ | 11.192 | 11.197 | MAIN!O384 |
| Pyrimidine | `^1B_1` | AVTZ | 7.474 | 7.473 | MAIN!L781 |
| Methylenecyclopropene | `^1A_1` | AVTZ | 6.12 | 6.134 | MAIN!L539 |
| Pyridazine | `^3B_2` | AVQZ | 4.348 | 4.349 | MAIN!O743 |
| Formaldehyde | `^3A_2` | AVQZ | 8.751 | 8.651 | MAIN!O419 |
| Methylenecyclopropene | `^1B_2` | AVTZ | 4.28 | 4.283 | MAIN!L536 |
| Methylenecyclopropene | `^1A_2` | AVTZ | 5.96 | 5.974 | MAIN!L538 |
| Methylenecyclopropene | `^1B_1` | AVTZ | 5.44 | 5.458 | MAIN!L537 |
| Acetone | `^1A_2` | AVTZ | 7.503 | 7.502 | MAIN!L7 |
| Nitrosomethane | `^3A'` | AVQZ | 5.331 | 5.531 | MAIN!O599 |
| Pyrimidine | `^1A_1` | AVTZ | 7.443 | 7.433 | MAIN!L780 |
| Pyridine | `^1B_1` | AVQZ | 7.89 | 7.790 | MAIN!O758 |
| Benzoxadiazole | `^1B_1` | AVTZ | 5.84 | 5.849 | MAIN!L133 |

The same reviewed fields are synchronized in the existing diet JSON copies wherever the corresponding states occur. Diet membership and the underlying calculated method energies are unchanged.

## Detailed spreadsheet alignment

| QUEST-Main.xlsx location | Corrected TBE | Treatment |
|---|---:|---|
| Formamide!T9 | 7.462 | Use the explicitly reviewed reference in place of the previous composite formula yielding 7.635. Raw method energies are retained. |
| BH!S4 | 2.901 | Round the existing reference calculation with `ROUND(P4,3)`. |
| BH!T4 | 2.891 | Retain the basis correction and report three decimals with `ROUND(S4+L4-K4,3)`. |
| Hydrogen chloride!W4 | 7.883 | Correct the detailed reference from 7.833. |

These four green selections confirm the existing JSON and aggregate values.

## Previously applied corrections retained

| Molecule | State | Basis | TBE | QUEST-All.xlsx location |
|---|---|---|---:|---|
| NH2 | `^2B_1` | AVQZ | 7.804 | RAD!M222 |
| NO | `^4\Sigma^-` | AVQZ | 6.380 | RAD!M244 |
| Azobenzene | `^1A_g` | AVTZ | 4.439 | CHROM!L38 |
| aza-BODIPY | `^3B_2` | AVTZ | 2.774 | CHROM!L33 |
| Azobenzene | `^1B_u` | AVTZ | 4.446 | CHROM!L39 |

The separate NO quartet `^4\Pi` AVQZ correction to **6.809 eV** is also retained.

The website and its benchmark downloads are generated from the corrected per-molecule JSON files by `website/build.py` on each push to `main`.
