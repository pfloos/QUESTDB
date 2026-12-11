## ✨ Active Space Information

This directory provides detailed information on the **active spaces** used in each CASSCF calculation. For every molecular system and transition, it includes a description of the active space configuration across symmetry representations.

---

### 🎯 Why Active Spaces Matter

In CASSCF-based methods, selecting an appropriate active space is **crucial**. It ensures that the most relevant electron correlation effects are captured while keeping computational demands within reasonable bounds. Designing a good active space requires a careful balance:

- ✅ **Include enough orbitals** to represent essential correlation effects
- ⚖️ **Avoid unnecessary orbitals** that increase the computational cost without added value

---

### 🧩 What's Included

For each system and transition, the following information is provided:

- The **number of active orbitals** used per **irreducible representation**
- Details on the **state-averaging procedure**, specifying the number of averaged states per irreducible representation
- A consistent inclusion of the **ground state** in the state-averaging procedure, even if it belongs to a different symmetry representation than the excited states

This documentation aims to provide full transparency and reproducibility for the active space choices in all multiconfigurational calculations.

---

### 📁 Repository Structure

```bash
cas/
├── docx/       # Human-readable active space info (.docx format)
├── json/       # JSON-formatted versions of the DOCX files
│   └── docx2json.py  # Script to convert DOCX files into JSON
├── out/        # Compressed CASSCF/MRPT output files (.tar.gz)
└── README.md   # This file
```

---

### 📄 File Naming Convention

All files follow a \`{molecule}_mrpt\` prefix convention to ensure consistency across \`.docx\`, \`.json\`, and \`.tar.gz\` outputs. For example:

- \`ch2o+_mrpt.docx\` → Active space description
- \`ch2o+_mrpt.json\` → Parsed JSON version of the above
- \`ch2o+_mrpt_output.tar.gz\` → Raw calculation outputs

---

### 📌 Notes

- All \`.docx\` files are manually curated and serve as the primary source of information.
- The \`.json\` files are intended for programmatic use (e.g., in workflows or pipelines).
- The \`.tar.gz\` files contain raw MRPT outputs, suitable for reference or re-analysis.


### QUESTDB website export

The [Downloads section](https://pfloos.github.io/QUESTDB/#downloads) offers a
ZIP of JSON tables generated directly from the DOCX files. Each table includes
the original column headings, ordered symmetry counts, method and IPEA
variants, frozen-core counts when given, and the original notes. For footnotes
that report active-space sizes or numerical level shifts, the export carries
those values as structured fields alongside the text. Alternate calculations
stacked within a cell are retained in source order. Blank and dash cells carry
no numerical energy.

CuCl and CuH rows also carry QUESTDB transition IDs. The molecular JSON
includes the individual CASSCF, CASPT2, and NEVPT2 results from these tables.
The CuH five-frozen-orbital CASPT2 variants correlate the Cu 3s and 3p shells.
For CuCl at aug-cc-pVDZ, the CASSCF and perturbation calculations use the
reported 12- and 13-orbital active spaces, respectively. The copper CASPT2
settings use the IPEA and intruder-state shift convention reported in
[Jacquemin et al. (2023)](https://doi.org/10.1021/acs.jctc.3c01080).
The [multireference row crosswalk](../audits/multireference-crosswalk.json) now
extends this linkage to other molecules using corroborated symmetry,
multiplicity, process, basis, and energy patterns. 574 of 586 source rows
(4,111 of 4,206 numerical variants) have a unique reviewed QUESTDB transition.
The remaining 12 rows stay in the archive without an inferred assignment.
State details on the website expose all assigned source measurements and
their reported settings. The primary benchmark values are unchanged:
additional, higher-precision, or differing source variants are stored with
`multireference_variant: true` in molecular JSON and reported separately.
Unresolved active-space alternatives are preserved as source candidate
settings, not silently assigned to an individual calculation.
