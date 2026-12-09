"""Preserve detailed workbook cells and attach uniquely matched measurements."""
import json
import re
import unicodedata
from collections import defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import load_workbook
from structured import measurement, split_level

BOOKS = dict(MAIN="Main", RAD="Rad", CHROM="Chrom", BIO="Bio", TM="TM")
SPIN = {"singlet": 1, "doublet": 2, "triplet": 3, "quartet": 4, "quintet": 5}
NUMBER = r"[+-]?\d+(?:\.\d+)?"
SHEET_ALIASES = {"Criegee inter.": "Criegee_intermediate", "Thioforma-S-oxide": "thioformaldehyde-S-oxide"}
BLOCK_ALIASES = {"Bimanes": {"Anti": "bimane_anti", "Syn": "bimane_syn"}}
EXCLUDED_ROWS = {
    ("CHROM", "Indacene", 7): "D17",
    ("CHROM", "Indacene", 8): "D17",
}
COMPONENT = re.compile(r"\[([12])\]")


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


def primary_rows(values, group, aliases, sheet_ids):
    """Read the primary table, including explicit species and geometry blocks."""
    state_column = 3 if values.cell(3, 3).value is None else 2
    start = 5 if group == "RAD" else 4
    end = next((n for n in range(start, values.max_row + 1)
                if any(isinstance(values.cell(n, c).value, str)
                       and re.fullmatch(r"(?:[dt]?AV[DTQ56]Z|6-31.*)", values.cell(n, c).value.strip(), re.I)
                       for c in range(1, state_column + 1))), values.max_row + 1)
    levels = {}
    for column in range(state_column + 1, values.max_column + 1):
        heading = values.cell(3, column).value
        basis = values.cell(4, column).value if group == "RAD" else None
        if basis:
            heading = str(heading) + "/" + str(basis) if heading else str(basis)
        single = re.fullmatch(r"%T1\s*\(([^)]+)\)", heading or "") if isinstance(heading, str) else None
        levels[column] = (*split_level(single[1] if single else heading,
                                      "aug-cc-pVTZ" if heading == "TBE" else None), bool(single))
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
        if value is None or not method or not basis:
            continue
        origin = dict(source, cell=cell.coordinate, original=value)
        kind, unit = "energy", "eV"
        extra = {}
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


def finite(value):
    return type(value) in (float, int)


def import_workbooks(root, output, collections, molecules):
    """Match by species, multiplicity, symmetry and a corroborating energy."""
    assignments = defaultdict(list)
    issues = []
    skipped_sheets = []
    exclusions = []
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
    linked = {}
    reviewed = []
    for sid, candidates in assignments.items():
        if len(candidates) == 1:
            linked[sid] = candidates[0][1]
            counts["linked_rows"] += len(candidates[0][0])
            counts["linked_states"] += 1
            reviewed.append(dict(state_id=sid, sources=candidates[0][0],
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
    counts["unresolved_rows"] = len(issues)
    counts["documented_exclusions"] = len(exclusions)
    counts["label_spin_conflicts"] = len(label_conflicts)
    (output / "workbook-reconciliation.json").write_text(json.dumps({
        "counts": dict(counts), "unresolved": issues, "unmatched_sheets": skipped_sheets, "assignments": reviewed,
        "excluded_rows": exclusions, "label_spin_conflicts": label_conflicts,
    }, ensure_ascii=False, indent=2))
    print("Workbook import:", dict(counts))
    return linked
