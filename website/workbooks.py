"""Preserve detailed workbook cells and attach uniquely matched measurements."""
import json
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import load_workbook
from structured import measurement, split_level, basis_name

BOOKS = dict(MAIN="Main", RAD="Rad", CHROM="Chrom", BIO="Bio", TM="TM")
SPIN = {"singlet": 1, "singulet": 1, "doublet": 2, "triplet": 3, "quartet": 4, "quintet": 5}
NUMBER = r"[+-]?\d+(?:\.\d+)?"
SHEET_ALIASES = {"Criegee inter.": "Criegee_intermediate", "Thioforma-S-oxide": "thioformaldehyde-S-oxide"}
BLOCK_ALIASES = {"Bimanes": {"Anti": "bimane_anti", "Syn": "bimane_syn"}}
EXCLUDED_ROWS = {
    ("CHROM", "Indacene", 7): "D17",
    ("CHROM", "Indacene", 8): "D17",
}
REVIEWED_BASIS_HEADERS = {
    # X4 = W4 + F4 - E4, where F3 is CC3/AVQZ and E3 is CC3/AVTZ.
    ("data/xlsx/QUEST-Main.xlsx", "HPO", "X3", "VQZ"): "aug-cc-pVQZ",
    ("data/xlsx/QUEST-Main.xlsx", "HPS", "X3", "VQZ"): "aug-cc-pVQZ",
    ("data/xlsx/QUEST-Main.xlsx", "HSiF", "X3", "VQZ"): "aug-cc-pVQZ",
    # HNC U4:U13 subtract the explicitly labelled CCSDTQ/6-31+G(d) column
    # from CCSDTQP. Nitroxyl Q5 also matches Table 1 of the doubles benchmark.
    ("data/xlsx/QUEST-Main.xlsx", "HNC", "T3", "6-31+G©"): "6-31+G*",
    ("data/xlsx/QUEST-Main.xlsx", "Nitroxyl", "Q3", "6-31+G()"): "6-31+G*",
    # The chromophores paper uses 6-31+G(d), AVDZ, and AVTZ for these CC calculations.
    ("data/xlsx/QUEST-Chrom.xlsx", "Naphthalimide", "C3", "6-31+G(s)"): "6-31+G*",
    # Indacene D3 confirmed by PF Loos on 2026-12-11 as a typo for 6-31+G(d).
    ("data/xlsx/QUEST-Chrom.xlsx", "Indacene", "D3", "6-31+G(s)"): "6-31+G*",
    # FCI columns in Table 3, doi:10.1021/acs.jctc.0c00227.
    ("data/xlsx/QUEST-Rad.xlsx", "CO+", "P3", "Pop"): "6-31+G*",
    ("data/xlsx/QUEST-Rad.xlsx", "H2BO", "Q3", "AVT2"): "aug-cc-pVTZ",
    ("data/xlsx/QUEST-Rad.xlsx", "NH2", "T3", "AVT2"): "aug-cc-pVTZ",
}
BLOCK_HEADER = re.compile(r"(?:[A-Za-z0-9()@_-]+/)?(?:[dt]?AV[DTQ56]Z|6-31[^/\s]*)(?:/(?:TD|TDA|BSE))?", re.I)
COMPONENT = re.compile(r"\[([12])\]")

# Explicit inline headers in the MAIN TBE search area, not the main header row.
# Import only the reviewed excitation rows, retaining the actual header locator.
INLINE_CCSDT3 = {
    "Dimethylaminobenzonitrile": (5, ("N", "O"), (6, 8, 9), ("CCSDT-3/6-31+G(d)", "CCSDT-3/AVTZ")),
    "Nitroaniline": (4, ("N", "O"), (5,), ("CCSDT-3/6-31+G(d)", "CCSDT-3/AVTZ")),
    "Nitrobenzene": (6, ("P", "Q"), (7,), ("CCSDT-3/ADZ", "CCSDT-3/ATZ")),
    "Nitropyridine N-oxide": (6, ("N", "O"), (7,), ("CCSDT-3/6-31+G(d)", "CCSDT-3/AVTZ")),
}


def inline_ccsdt3_measurements(values, row, path):
    if path != "data/xlsx/QUEST-Main.xlsx" or "table_block" in row["source"]:
        return []
    spec = INLINE_CCSDT3.get(values.title)
    if spec is None:
        return []
    header_row, columns, rows, headings = spec
    number = row["source"]["row"]
    if number not in rows:
        return []
    # A changed layout or non-numeric cell requires source review, not an inferred basis.
    if not re.search(r"\bCT\b", row["source"].get("label", "")):
        raise ValueError(f"Reviewed inline CCSDT-3 row changed: {values.title} {number}")
    items = []
    for column, heading in zip(columns, headings):
        header = values[f"{column}{header_row}"]
        cell = values[f"{column}{number}"]
        if header.value != heading or not finite(cell.value):
            raise ValueError(f"Reviewed inline CCSDT-3 cell changed: {values.title} {cell.coordinate}")
        method, basis = split_level(heading)
        origin = dict(path=path, **row["source"], cell=cell.coordinate,
                      original=cell.value, method_header=heading, method_header_cell=header.coordinate)
        items.append(measurement("energy", cell.value, "eV", origin, method, basis))
    return items



# Table 1 of JCTC 20 (2024) 5655, DOI 10.1021/acs.jctc.4c00410
# independently identifies all three values and basis sets for ethylene 1Ag.
# The shared column header U3/V3 applies to other states, not this one row.
ETHYLENE_CIPSI_ROW = {
    "U7": ("13.387(3)", "6-31+G*", "CIPSI/AVDZ"),
    "V7": ("13.068(10)", "aug-cc-pVDZ", "CIPSI/AVTZ"),
    "W7": ("12.898(29)", "aug-cc-pVTZ", None),
}
DOUBLE_EXCITATION_PUBLICATION = "10.1021/acs.jctc.4c00410"


def reviewed_double_excitation_row(values, row, path, origin, cell, header, method, basis):
    if path != "data/xlsx/QUEST-Main.xlsx" or "table_block" in row["source"]:
        return method, basis
    if values.title != "Ethylene" or cell.coordinate not in ETHYLENE_CIPSI_ROW:
        return method, basis
    old_value, corrected_basis, printed_header = ETHYLENE_CIPSI_ROW[cell.coordinate]
    if cell.value != old_value or header.value != printed_header or row["source"].get("label") != "Ag (Val, dou, pi,pi-pi*,pi*,pi*)":
        raise ValueError(f"Review the ethylene CIPSI source cell {cell.coordinate}")
    origin.update(reviewed_publication_doi=DOUBLE_EXCITATION_PUBLICATION, reviewed_publication_table="Table 1",
                  basis_review="The published ethylene 1Ag FCI row gives this value and basis; the common workbook header is not applicable to this row.")
    return "CIPSI", corrected_basis


def benzoquinone_pc_nevpt2(values, row, path):
    if (path != "data/xlsx/QUEST-Main.xlsx" or "table_block" in row["source"]
            or values.title != "Benzoquinone" or row["source"]["row"] != 6):
        return []
    value, header = values["R6"], values["S6"]
    if value.value != 4.566 or header.value != "PC-NEVPT2" or row["source"].get("label") != "Ag (Val, dou, n,n-pi*,pi*)":
        raise ValueError("Review the benzoquinone PC-NEVPT2 source cells R6/S6")
    origin = dict(path=path, **row["source"], cell=value.coordinate,
                  original=value.value, method_header=header.value, method_header_cell=header.coordinate,
                  reviewed_publication_doi=DOUBLE_EXCITATION_PUBLICATION, reviewed_publication_table="Table 1",
                  basis_review="Published benzoquinone genuine double 1Ag PC-NEVPT2/AVTZ (also the TBE).")
    return [measurement("energy", value.value, "eV", origin, "PC-NEVPT2", "aug-cc-pVTZ")]


def normalized(label):
    label = unicodedata.normalize("NFKC", str(label)).casefold().replace('"', "''")
    return re.sub(r"[\s_{}\\]", "", label)


def symmetry(label):
    label = str(label).strip().split("(", 1)[0].split("[F]", 1)[0]
    label = COMPONENT.sub("", label)
    label = re.sub(r"\s+(?:Ryd|Val|Mix).*$", "", label, flags=re.I)
    label = re.sub(r"^\^?\d+", "", normalized(label)).replace("^", "")
    for greek, name in {"σ": "sigma", "π": "pi", "δ": "delta", "φ": "phi"}.items():
        label = label.replace(greek, name)
    linear = re.fullmatch(r"(sigma|pi|delta|phi)([+-]?)([gu]?)([+-]?)", label)
    if linear:
        name, first_sign, parity, last_sign = linear.groups()
        return name + parity + first_sign + last_sign
    return label


def primary_rows(values, group, aliases, sheet_ids, method_row=3, data_start=None, declared_basis=None):
    """Read the primary table, including explicit species and geometry blocks."""
    state_column = 3 if values.cell(3, 3).value is None else 2
    start = data_start if data_start is not None else (5 if group == "RAD" else 4)
    end = next((n for n in range(start, values.max_row + 1)
                if any(isinstance(values.cell(n, c).value, str)
                       and BLOCK_HEADER.fullmatch(values.cell(n, c).value.strip())
                       for c in range(1, state_column + 1))), values.max_row + 1)
    levels = {}
    for column in range(state_column + 1, values.max_column + 1):
        heading = values.cell(method_row, column).value
        basis = values.cell(4, column).value if group == "RAD" and method_row == 3 else None
        if basis:
            heading = str(heading) + "/" + str(basis) if heading else str(basis)
        single = re.fullmatch(r"%T1\s*\(([^)]+)\)", heading or "") if isinstance(heading, str) else None
        orbital = re.fullmatch(r"MO\s*\((.+)\)", heading or "") if isinstance(heading, str) else None
        level = single[1] if single else orbital[1] if orbital else heading
        levels[column] = (*split_level(level,
                                      "aug-cc-pVTZ" if heading == "TBE" else declared_basis), bool(single))
    anchors = [c for c, (method, basis, _) in levels.items()
               if basis == "aug-cc-pVTZ" and method == ("CC3" if group == "TM" else "TBE")]
    spin, context, fluorescence = None, None, False
    molecule_ids = sheet_ids
    rows = []
    for number in range(start, end):
        first = values.cell(number, 1).value
        spin_label = values.cell(number, state_column - 1).value
        if isinstance(spin_label, str):
            spin_token = spin_label.split("/", 1)[0].split("[", 1)[0].strip().casefold()
            if spin_token in SPIN:
                spin = SPIN[spin_token]
                fluorescence = "[F]" in spin_label
                if "/" in spin_label:
                    context = spin_label.split("/", 1)[1].strip()
        if state_column == 3 and isinstance(first, str):
            context = first.strip()
            alias = BLOCK_ALIASES.get(values.title, {}).get(context, context)
            if not sheet_ids:
                molecule_ids = aliases.get(normalized(alias), set())
        label = values.cell(number, state_column).value
        if not isinstance(label, str) or not re.match(r"(?:[ABDE]|Sigma|Pi|Delta|Phi)", label):
            continue
        source = dict(sheet=values.title, row=number, label=label, multiplicity=spin, fluorescence=fluorescence)
        if context:
            source["geometry_or_species_label"] = context
        component = COMPONENT.search(label)
        if component:
            source["component"] = component[1]
        anchor_values = [values.cell(number, c).value for c in anchors if finite(values.cell(number, c).value)]
        rows.append(dict(source=source, label=label, spin=spin, molecule_ids=molecule_ids,
                         anchors=anchor_values, fluorescence=fluorescence, component=component[1] if component else None))
    return rows, levels, start, end


def row_measurements(values, row, levels, start, end, path):
    items = []
    source = dict(path=path, **row["source"])
    for column, (method, basis, singles) in levels.items():
        cell = values.cell(source["row"], column)
        value = cell.value
        if value is None:
            continue
        header_row = 3 if start == 5 and "table_block" not in source else start - 1
        header = values.cell(header_row, column)
        origin = dict(source, cell=cell.coordinate, original=value,
                      method_header=header.value, method_header_cell=header.coordinate)
        kind, unit = "energy", "eV"
        method, basis = reviewed_double_excitation_row(values, row, path, origin, cell, header, method, basis)
        extra = {}
        software_row = 2 if start == 5 and "table_block" not in source else start - 2
        software = values.cell(software_row, column).value
        if isinstance(software, str):
            origin["software_label"] = software
        if method == "SOS/ADC(2)" and software in {"TM", "QC"}:
            method = f"SOS-ADC(2) [{software}]"
        else:
            method = {"SOS/CC2": "SOS-CC2", "SCS/CC2": "SCS-CC2"}.get(method, method)
        if method == "ADC(2.5)":
            parents = [(c, values.cell(source["row"], c).value) for c, level in levels.items()
                       if level[0] in {"ADC(2)", "ADC(3)"} and level[1] == basis]
            if len(parents) == 2 and all(finite(v) for _, v in parents):
                value = float(sum(Decimal(str(v)) for _, v in parents) / 2)
                extra["derivation"] = "Arithmetic mean of source ADC(2) and ADC(3)"
                origin["parent_cells"] = [values.cell(source["row"], c).coordinate for c, _ in parents]
        neighboring_diagnostic = ("table_block" not in source and column > 1
            and values.cell(header_row, column - 1).value == header.value
            and any(isinstance(values.cell(r, column - 1).value, str)
                    and re.match(r"\s*<r\^?2>", values.cell(r, column - 1).value)
                    for r in range(start, end)))
        if neighboring_diagnostic:
            items.append(measurement("source_diagnostic", value, None, origin, method, basis,
                                     diagnostic_context="Column adjacent to a spatial-extent diagnostic"))
            continue
        symmetry_header = re.fullmatch(r"([CD]\d+[hv]?)\s+sym", str(header.value), re.I)
        if symmetry_header:
            items.append(measurement("computational_symmetry", value, None, origin,
                                     point_group=symmetry_header[1]))
            continue
        if not method:
            continue
        if not basis:
            raw_method, separator, raw_basis = method.rpartition("/")
            if not separator or not re.match(r"(?:6-31|AVT2|VQZ|Pop)", raw_basis):
                continue
            method = {"CISPI": "CIPSI"}.get(raw_method, raw_method)
            extra["basis_source_label"] = raw_basis
            basis = REVIEWED_BASIS_HEADERS.get((path, values.title, header.coordinate, raw_basis))
            if basis is None:
                extra["basis_status"] = "unresolved"
        core_variant = re.fullmatch(r"(.+) \((\d+) Cores\)", method)
        if core_variant:
            method = core_variant[1]
            extra["settings"] = dict(frozen_core_orbitals=int(core_variant[2]))
        if str(header.value).startswith("MO ("):
            items.append(measurement("orbital_assignment", value, None, origin, method, basis, **extra))
            continue
        if row["component"]:
            extra["component"] = row["component"]
        if singles and finite(value):
            kind, unit = "single_excitation_percent", "%"
        elif isinstance(value, str):
            marker = re.fullmatch(rf"\s*(f|<r\^?2>|S\^2)\s*=\s*({NUMBER})\s*", value, re.I)
            uncertainty = re.fullmatch(rf"({NUMBER})\((\d+)\)", value.strip())
            if marker:
                kind, unit = {"f": ("oscillator_strength", "1"), "<r2>": ("spatial_extent", None),
                              "s^2": ("spin_squared", "1")}[marker[1].lower().replace("r^", "r")]
                value = float(marker[2])
            elif uncertainty:
                value = float(uncertainty[1])
                decimals = len(uncertainty[1].partition(".")[2])
                extra["uncertainty"] = int(uncertainty[2]) / 10**decimals
            elif "=>" in value or "→" in value:
                kind, unit = "orbital_assignment", None
            else:
                continue
        elif not finite(value):
            continue
        elif any(isinstance(values.cell(r, column).value, str)
                 and re.match(r"\s*(?:<r\^?2>|f\s*=|S\^2)", values.cell(r, column).value)
                 for r in range(start, end)):
            continue
        items.append(measurement(kind, value, unit, origin, method, basis, **extra))
    items.extend(inline_ccsdt3_measurements(values, row, path))
    items.extend(benzoquinone_pc_nevpt2(values, row, path))
    return items


def match_rows(rows, candidates, group, values, levels):
    """Require spin, symmetry, and corroborating references for every match."""
    first = rows[0]
    same_species = [r for r in candidates if r["moleculeId"] in first["molecule_ids"]]
    matching_labels = [r for r in same_species if r["spin"] == first["spin"]
                       and r["fluorescence"] == first["fluorescence"]
                       and symmetry(r["state"]) == symmetry(first["label"])]
    anchors = [r["anchors"][0] for r in rows if r["anchors"]]
    expected = sum(anchors) / len(anchors) if anchors else None
    tolerance = 0.00051 if len(rows) == 2 else 0.00005
    matches = []
    for row in matching_labels:
        anchor = row["fields"].get("CC3") if group == "TM" else row["energy"]
        if not finite(anchor) or expected is None or abs(anchor - expected) >= tolerance:
            continue
        if len(rows) == 2:
            # The existing aggregate must also corroborate the component-mean CC3 energy.
            column = next((c for c, level in levels.items() if level[:2] == ("RO-CC3", "aug-cc-pVTZ")), None)
            components = [values.cell(r["source"]["row"], column).value for r in rows] if column else []
            reference = row["fields"].get("RO-CC3")
            if not all(finite(v) for v in components) or not components or not finite(reference):
                continue
            if abs(sum(components) / 2 - reference) >= 0.00051:
                continue
        matches.append(row)
    return matches, matching_labels, same_species, expected


def row_assignment_key(row):
    context = normalized(row["source"].get("geometry_or_species_label", ""))
    if context not in {"planar", "twisted", "c2h", "d2h", "anti", "syn"}:
        context = ""
    return (tuple(sorted(row["molecule_ids"])), row["spin"], symmetry(row["label"]),
            row["component"], row["fluorescence"], context)


def finite(value):
    return type(value) in (float, int)


def import_workbooks(root, output, collections, molecules):
    """Match by species, multiplicity, symmetry and a corroborating energy."""
    assignments = defaultdict(list)
    issues = []
    skipped_sheets = []
    exclusions = []
    benchmark_issues = []
    benchmark_links = defaultdict(list)
    counts = defaultdict(int)
    aliases = defaultdict(set)
    for mid, molecule in molecules.items():
        for label in [mid, molecule["name"], *molecule["aliases"]]:
            aliases[normalized(label)].add(mid)
    with ZipFile(output / "QUESTDB-workbook-cells.zip", "w", ZIP_DEFLATED) as archive:
        for group, name in {"ALL": "All", **BOOKS}.items():
            path = f"data/xlsx/QUEST-{name}.xlsx"
            workbook = load_workbook(root / path)
            cached = load_workbook(root / path, data_only=True)
            for sheet in workbook:
                values = cached[sheet.title]
                cells = {}
                for line in sheet:
                    for cell in line:
                        if cell.value is None:
                            continue
                        entry = {"value": values[cell.coordinate].value}
                        if cell.data_type == "f":
                            entry["formula"] = cell.value
                        if cell.number_format != "General":
                            entry["format"] = cell.number_format
                        if cell.comment:
                            entry["comment"] = cell.comment.text
                        cells[cell.coordinate] = entry
                archive.writestr(f"{name}/{sheet.title}.json", json.dumps({
                    "path": path, "sheet": sheet.title, "merged_ranges": sorted(map(str, sheet.merged_cells.ranges)),
                    "cells": cells,
                }, ensure_ascii=False, default=str, allow_nan=False))
                counts["sheets"] += 1
                counts["nonempty_cells"] += len(cells)
                if group == "ALL":
                    continue
                sheet_id = SHEET_ALIASES.get(sheet.title, sheet.title)
                ids = aliases.get(normalized(sheet_id), set())
                rows, levels, start, end = primary_rows(values, group, aliases, ids)
                if rows and not any(r["molecule_ids"] for r in rows):
                    skipped_sheets.append(dict(path=path, sheet=sheet.title, reason="No molecular alias"))
                resolved_rows = {}
                index = 0
                while index < len(rows):
                    sources = [rows[index]]
                    if (rows[index]["component"] == "1" and index + 1 < len(rows)
                            and rows[index + 1]["component"] == "2"
                            and rows[index]["spin"] == rows[index + 1]["spin"]
                            and rows[index]["molecule_ids"] == rows[index + 1]["molecule_ids"]
                            and symmetry(rows[index]["label"]) == symmetry(rows[index + 1]["label"])):
                        sources.append(rows[index + 1])
                    index += len(sources)
                    excluded_note = EXCLUDED_ROWS.get((group, sheet.title, sources[0]["source"]["row"]))
                    if excluded_note:
                        note = values[excluded_note].value
                        if not isinstance(note, str) or "Removed from the database" not in note:
                            raise ValueError(f"Review the exclusion note in {path}, {sheet.title}, {excluded_note}")
                        exclusions.append(dict(path=path, **sources[0]["source"],
                                               reason="Explicit source exclusion", note_cell=excluded_note, note=note))
                        continue
                    matches, labels, species, anchor = match_rows(sources, collections[group], group, values, levels)
                    if len(matches) != 1:
                        if not species:
                            reason = "No molecular alias"
                        elif anchor is None:
                            reason = "Missing reference energy"
                        elif not labels:
                            reason = "No matching multiplicity and symmetry"
                        elif len(matches) > 1:
                            reason = "Multiple matching states"
                        else:
                            reason = "Reference or component-mean CC3 disagreement"
                        for row in sources:
                            issues.append(dict(path=path, **row["source"], reason=reason,
                                               source_spin=row["spin"], source_reference=anchor,
                                               candidates=[dict(state_id=r["stateId"], label=r["state"],
                                                                spin=r["spin"], reference=r["energy"])
                                                           for r in (labels or species)]))
                        continue
                    source = [dict(path=path, **r["source"]) for r in sources]
                    items = [item for row in sources
                             for item in row_measurements(values, row, levels, start, end, path)]
                    assignments[matches[0]["stateId"]].append((source, items))
                    for row in sources:
                        resolved_rows[row["source"]["row"]] = matches[0]["stateId"]
                block_row = end
                while block_row < values.max_row:
                    marker = next((values.cell(block_row, c).value for c in range(1, 4)
                                   if isinstance(values.cell(block_row, c).value, str)
                                   and BLOCK_HEADER.fullmatch(values.cell(block_row, c).value.strip())), None)
                    if marker is None:
                        break
                    parts = marker.strip().split("/")
                    declared = next(part for part in parts if re.fullmatch(r"[dt]?AV[DTQ56]Z|6-31.*", part, re.I))
                    benchmark_rows, benchmark_levels, benchmark_start, benchmark_end = primary_rows(
                        values, group, aliases, ids, method_row=block_row + 1, data_start=block_row + 2,
                        declared_basis=basis_name(declared))
                    scheme = parts[-1] if parts[-1] in {"TD", "TDA", "BSE"} else None
                    for column, (method, basis, single) in list(benchmark_levels.items()):
                        if not method:
                            continue
                        method = {"STEOM": "STEOM-CCSD", "tHCTHHyb": "t-HCTHhyb", "CISPI": "CIPSI"}.get(method, method)
                        if scheme == "TDA":
                            method = "TDA-" + method
                        elif scheme == "BSE":
                            parent = values.cell(block_row, column).value
                            for merged in values.merged_cells.ranges:
                                if merged.min_row == block_row and merged.min_col <= column <= merged.max_col:
                                    parent = values.cell(block_row, merged.min_col).value
                            if not isinstance(parent, str) or "BSE/" not in parent:
                                raise ValueError(f"Missing BSE parent in {path}, {sheet.title}, column {column}")
                            method = parent + "@" + {"CAM": "CAM-B3LYP"}.get(method, method)
                        elif len(parts) == 2 and parts[0] != declared:
                            method = parts[0] + " (" + method + ")"
                        benchmark_levels[column] = method, basis, single
                    primary_keys = defaultdict(list)
                    for row in rows:
                        primary_keys[row_assignment_key(row)].append(row)
                    occurrences = defaultdict(int)
                    per_state = defaultdict(list)
                    for row in benchmark_rows:
                        key = row_assignment_key(row)
                        occurrence = occurrences[key]
                        occurrences[key] += 1
                        primary = primary_keys.get(key, [])
                        if occurrence >= len(primary):
                            benchmark_issues.append(dict(path=path, **row["source"], reason="No matching primary row and occurrence"))
                            continue
                        primary_number = primary[occurrence]["source"]["row"]
                        if (group, sheet.title, primary_number) in EXCLUDED_ROWS:
                            continue
                        sid = resolved_rows.get(primary_number)
                        if sid is None:
                            benchmark_issues.append(dict(path=path, **row["source"], reason="Primary row has no curated state assignment"))
                            continue
                        row["source"].update(table_block=marker, primary_row=primary_number)
                        per_state[sid].extend(row_measurements(values, row, benchmark_levels, benchmark_start, benchmark_end, path))
                        benchmark_links[sid].append(dict(path=path, **row["source"]))
                        counts["linked_benchmark_rows"] += 1
                    for sid, items in per_state.items():
                        if len(assignments[sid]) != 1:
                            raise ValueError(f"Ambiguous primary assignment for {sid}")
                        assignments[sid][0][1].extend(items)
                    block_row = benchmark_end
    linked = {}
    reviewed = []
    for sid, candidates in assignments.items():
        if len(candidates) == 1:
            linked[sid] = candidates[0][1]
            counts["linked_rows"] += len(candidates[0][0])
            counts["linked_states"] += 1
            reviewed.append(dict(state_id=sid, sources=candidates[0][0], benchmark_sources=benchmark_links.get(sid, []),
                                 match="component pair and corroborating CC3 mean" if len(candidates[0][0]) == 2
                                 else "species, multiplicity, symmetry and reference energy"))
            counts["linked_measurements"] += len(linked[sid])
        else:
            issues.extend(dict(row, candidates=[sid], reason="multiple workbook rows")
                          for sources, _ in candidates for row in sources)
    label_conflicts = []
    reviewed_by_id = {entry["state_id"]: entry for entry in reviewed}
    for group, rows in collections.items():
        if group not in BOOKS:
            continue
        for row in rows:
            printed_spin = re.match(r"\^(\d+)", row["state"])
            if printed_spin and int(printed_spin[1]) != row["spin"]:
                confirmed = reviewed_by_id.get(row["stateId"], {}).get("sources", [])
                label_conflicts.append(dict(collection=group, path=row["source"], state_id=row["stateId"],
                                            label=row["state"], label_multiplicity=int(printed_spin[1]),
                                            spin_field=row["spin"], reference=row["energy"], workbook_sources=confirmed))
    unverified_headers = {}
    for items in linked.values():
        for item in items:
            if item.get("basis_status") == "unresolved":
                source = item["source"]
                key = source["path"], source["sheet"], source["method_header_cell"]
                unverified_headers[key] = dict(path=source["path"], sheet=source["sheet"],
                                               cell=source["method_header_cell"], label=source["method_header"],
                                               basis_source_label=item["basis_source_label"])
    counts["unresolved_basis_headers"] = len(unverified_headers)
    counts["unresolved_rows"] = len(issues)
    counts["unresolved_benchmark_rows"] = len(benchmark_issues)
    counts["documented_exclusions"] = len(exclusions)
    counts["label_spin_conflicts"] = len(label_conflicts)
    (output / "workbook-reconciliation.json").write_text(json.dumps({
        "counts": dict(counts), "unresolved": issues, "unmatched_sheets": skipped_sheets, "assignments": reviewed,
        "excluded_rows": exclusions, "label_spin_conflicts": label_conflicts, "unresolved_benchmark_rows": benchmark_issues, "unresolved_basis_headers": list(unverified_headers.values()),
    }, ensure_ascii=False, indent=2))
    print("Workbook import:", dict(counts))
    return linked
