# 🧬 XYZ Molecular Structures

Welcome to the **XYZ Molecular Structures** directory of the QUEST database!

This folder provides the **Cartesian coordinates** for each molecule in the **standard `.xyz` file format**, ready for use in computational chemistry applications.

## 📂 Organization

- Each documented structure is stored in a **separate `.xyz` file**. A molecule can have multiple structures (GS, ES, isomer or conformer); consult the [geometry registry](../registry.json) and [guide](../README.md) for canonical IDs and original charged benchmark coordinates.
- File names are organized systematically to facilitate **direct integration into quantum chemistry software**.

## ⚡ Important Information

> **Units:**  
> All geometries are expressed in **Angstrom**.
> We provide the Chemical Abstracts Service Registry Number (CASRN) for each system, a unique numerical identifier assigned to every chemical substance described in the open scientific literature.
> The level of theory used to optimize each geometry is also provided (FC stands for frozen core).

## 🎯 Purpose

These files are intended to support:
- **Benchmark studies** of excited-state methods
- **Reproducibility** of high-level calculations
- **Simulation setups** for quantum chemical and photochemical research

We recommend using the provided coordinates **without modification** to ensure consistency with the QUEST reference data.
