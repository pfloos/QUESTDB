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


def normalized(label):
    label = unicodedata.normalize("NFKC", str(label)).casefold().replace('"', "''")
    return re.sub(r"[\s_{}\\]", "", label)


def symmetry(label):
    label = normalized(label).split("(", 1)[0].split("[f]", 1)[0]
    return re.sub(r"^\^?\d+(?:\^\d+)?|\^", "", label)


def finite(value):
    return type(value) in (float, int)


def import_workbooks(root, output, collections, molecules):
    """Match by species, multiplicity, symmetry and a corroborating energy."""
    assignments = defaultdict(list)
    issues = []
    skipped_sheets = []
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
                ids = aliases[normalized(sheet.title)]
                candidates = [r for r in collections[group] if r["moleculeId"] in ids]
                start = 5 if group == "RAD" else 4
                levels = {}
                for c in range(3, values.max_column + 1):
                    head = values.cell(3, c).value
                    if group == "RAD" and values.cell(4, c).value:
                        head = str(head) + "/" + str(values.cell(4, c).value) if head else str(values.cell(4, c).value)
                    single = re.fullmatch(r"%T1\s*\(([^)]+)\)", head or "") if isinstance(head, str) else None
                    levels[c] = (*split_level(single[1] if single else head, "aug-cc-pVTZ" if head == "TBE" else None), bool(single))
                anchors = [c for c, (method, basis, _) in levels.items()
                           if basis == "aug-cc-pVTZ" and method == ("CC3" if group == "TM" else "TBE")]
                if not candidates or not anchors:
                    skipped_sheets.append(dict(path=path, sheet=sheet.title, reason="No molecular alias" if not candidates else "No supported AVTZ anchor header"))
                spin = None
                for n in range(start, values.max_row + 1):
                    first, label = values.cell(n, 1).value, values.cell(n, 2).value
                    if n > start and isinstance(first, str) and re.fullmatch(r"(?:[dt]?AV[DTQ56]Z|6-31.*)", first.strip(), re.I):
                        break
                    if isinstance(first, str):
                        spin = SPIN.get(first.strip().casefold(), spin)
                    if not isinstance(label, str) or not any(finite(values.cell(n, c).value) for c in anchors):
                        continue
                    anchor_values = [values.cell(n, c).value for c in anchors if finite(values.cell(n, c).value)]
                    matches = []
                    for row in candidates:
                        anchor = row["fields"].get("CC3") if group == "TM" else row["energy"]
                        if (row["spin"] == spin and symmetry(row["state"]) == symmetry(label)
                                and finite(anchor) and any(abs(anchor - v) < 0.00005 for v in anchor_values)):
                            matches.append(row)
                    source = dict(path=path, sheet=sheet.title, row=n, label=label)
                    if len(matches) != 1:
                        issues.append(dict(source, candidates=[r["stateId"] for r in matches]))
                        continue
                    items = []
                    for c, (method, basis, singles) in levels.items():
                        cell = values.cell(n, c)
                        v = cell.value
                        if v is None or not method or not basis:
                            continue
                        origin = dict(source, cell=cell.coordinate, original=v)
                        kind, unit = "energy", "eV"
                        extra = {}
                        if singles and finite(v):
                            kind, unit = "single_excitation_percent", "%"
                        elif isinstance(v, str):
                            marker = re.fullmatch(rf"\s*(f|<r\^?2>|S\^2)\s*=\s*({NUMBER})\s*", v, re.I)
                            uncertainty = re.fullmatch(rf"({NUMBER})\((\d+)\)", v.strip())
                            if marker:
                                kind, unit = {"f": ("oscillator_strength", "1"), "<r2>": ("spatial_extent", None),
                                              "s^2": ("spin_squared", "1")}[marker[1].lower().replace("r^", "r")]
                                v = float(marker[2])
                            elif uncertainty:
                                v = float(uncertainty[1])
                                decimals = len(uncertainty[1].partition(".")[2])
                                extra["uncertainty"] = int(uncertainty[2]) / 10**decimals
                            elif "=>" in v or "→" in v:
                                kind, unit = "orbital_assignment", None
                            else:
                                continue
                        elif not finite(v):
                            continue
                        elif any(isinstance(values.cell(r, c).value, str)
                                 and re.match(r"\s*(?:<r\^?2>|f\s*=|S\^2)", values.cell(r, c).value)
                                 for r in range(start, values.max_row + 1)):
                            # Numeric cells in diagnostic columns need their original context.
                            continue
                        items.append(measurement(kind, v, unit, origin, method, basis, **extra))
                    assignments[matches[0]["stateId"]].append((source, items))
    linked = {}
    for sid, candidates in assignments.items():
        if len(candidates) == 1:
            linked[sid] = candidates[0][1]
            counts["linked_rows"] += 1
            counts["linked_measurements"] += len(linked[sid])
        else:
            issues.extend(dict(source, candidates=[sid], reason="multiple workbook rows") for source, _ in candidates)
    counts["unresolved_rows"] = len(issues)
    (output / "workbook-reconciliation.json").write_text(json.dumps({
        "counts": dict(counts), "unresolved": issues, "unmatched_sheets": skipped_sheets,
    }, ensure_ascii=False, indent=2))
    print("Workbook import:", dict(counts))
    return linked
