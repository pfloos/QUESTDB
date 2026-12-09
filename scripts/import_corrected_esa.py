"""Transcribe the ground-geometry ESA tables from the corrected supplement.

Usage: python -P scripts/import_corrected_esa.py ct6c00505_si_001.pdf
Requires PyMuPDF. The source PDF is identified by its SHA-256 digest.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "website"))
from structured import split_level

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    20: (63, 63), 21: (64, 64), 22: (65, 65), 23: (66, 66), 24: (67, 67), 25: (68, 68),
    26: (70, 72), 27: (73, 75), 28: (76, 78), 29: (79, 81), 30: (82, 84), 31: (85, 87),
    32: (89, 91), 33: (93, 95), 34: (96, 98), 35: (99, 101),
    36: (102, 104), 37: (105, 107),
}
DESCRIPTION = {
    "geometry": "Ground-state geometry as reported in the corrected ESA supplement",
    "strength_convention": "Values as tabulated, without degeneracy rescaling or sign changes",
    "state_ids": "Paper-local IDs. The leading numeral in a printed label is the root within its symmetry.",
}
N = re.compile(r"[+−-]?\d+\.\d+|[-–—×]+")
MISSING = {"-", "–", "—", "×", "--"}


def parse_page(page, table, molecule):
    fields = page.get_text().splitlines()
    start = next(i for i, field in enumerate(fields) if field.casefold() == "molecule")
    if fields[start + 1:start + 3] != ["State1", "State2"]:
        raise ValueError(f"S{table}: unexpected state columns")
    width = 8 if table in range(20, 34) or table == 35 else 6
    end = start + 3 + width
    headings = fields[start + 3:end]
    positions = [i for i, value in enumerate(headings) if value == "∆Em,n"]
    if not positions or positions[0] != 0:
        raise ValueError(f"S{table}: could not identify energy columns {headings}")
    methods = fields[start - len(positions):start]
    sections = []
    for i, (a, b) in enumerate(zip(positions, [*positions[1:], width])):
        level = methods[i].replace("CAMB3LYP", "CAM-B3LYP")
        if table == 32:
            level = "ISR-ADC(2)/" + level
        if table >= 33:
            if not level.startswith(("ISR-", "EOM-")):
                level = "QR-" + level if "(TDA)" in level else "QR-TDDFT/" + level
            basis = "d-aug-cc-pVTZ"
            method = level
        else:
            method, basis = split_level(level)
        if not basis:
            raise ValueError(f"S{table}: missing basis")
        observable = {"∆Em,n": ("energy", "eV", None), "f l": ("oscillator_strength", "1", "length"),
                      "f v": ("oscillator_strength", "1", "velocity"), "f m": ("oscillator_strength", "1", "mixed")}
        sections.extend((method, basis, *observable[h]) for h in headings[a:b])
    remaining = fields[end:-1]
    result = []
    while remaining:
        if len(remaining) >= 3 and N.fullmatch(remaining[2]):
            if molecule is None or len(remaining) < width + 2:
                raise ValueError(f"S{table}: missing molecule or truncated row")
            initial, final, *vals = remaining[:width + 2]
            if not all(N.fullmatch(v) for v in vals):
                raise ValueError(f"S{table}: expected numeric cells, got {vals}")
            result.append((molecule, initial, final, [
                dict(method=method, basis=basis, observable=obs, unit=unit,
                     **({"gauge": gauge} if gauge else {}),
                     value=None if v in MISSING else float(v.replace("−", "-")), printed_value=v,
                     source={"table": f"S{table}", "pdf_page": page.number + 1})
                for (method, basis, obs, unit, gauge), v in zip(sections, vals)
            ]))
            del remaining[:width + 2]
        elif len(remaining) >= 4 and N.fullmatch(remaining[3]):
            molecule = remaining.pop(0)
        else:
            raise ValueError(f"S{table} p{page.number + 1}: cannot parse {remaining[:12]}")
    return molecule, result


def import_pdf(source):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    document = pymupdf.open(source)
    if len(document) != 134 or "Š" not in document.metadata.get("author", "") and "Excited" not in document[0].get_text():
        raise ValueError("Expected the corrected 134-page ESA supplement")
    transitions = {}
    counts = {}
    for table, (first, last) in TABLES.items():
        molecule = None
        seen = set()
        for i in range(first - 1, last):
            molecule, rows = parse_page(document[i], table, molecule)
            for name, initial, final, results in rows:
                key = name, initial, final
                if key in seen:
                    raise ValueError(f"S{table}: duplicate transition {key}")
                seen.add(key)
                identifier = "esa-" + hashlib.sha256("|".join(key).encode()).hexdigest()[:16]
                initial_id = "esa-state-" + hashlib.sha256((name + "|" + initial).encode()).hexdigest()[:16]
                final_id = "esa-state-" + hashlib.sha256((name + "|" + final).encode()).hexdigest()[:16]
                t = transitions.setdefault(key, dict(id=identifier, process="excited_state_absorption",
                                                      initial_state_id=initial_id, final_state_id=final_id,
                                                      molecule=name, initial_state_label=initial,
                                                      final_state_label=final, results=[]))
                t["results"].extend(results)
        counts[str(table)] = len(seen)
        if len(seen) != (11 if table <= 25 else 53):
            raise ValueError(f"S{table}: unexpected transition count {len(seen)}")
    if len(transitions) != 53:
        raise ValueError(f"ESA transition labels disagree across tables: {len(transitions)}")
    return dict(schema_version=2, collection="ESA", source={
        "publication_doi": "10.1021/acs.jctc.5c00159", "supplement_doi": "10.1021/acs.jctc.6c00505.s001",
        "sha256": digest, **DESCRIPTION,
    }, table_counts=counts, transitions=list(transitions.values()))


if __name__ == "__main__":
    data = import_pdf(Path(sys.argv[1]))
    destination = ROOT / "data/properties/esa-ground-geometry.json"
    # One row per transition keeps the tracked file reviewable without expanding every value.
    head = {k: v for k, v in data.items() if k != "transitions"}
    text = json.dumps(head, ensure_ascii=False, indent=2)[:-2] + ',\n  "transitions": [\n'
    text += ",\n".join("    " + json.dumps(row, ensure_ascii=False) for row in data["transitions"])
    destination.write_text(text + "\n  ]\n}\n", encoding="utf-8")
    print(f"Imported {len(data['transitions'])} transitions from {len(TABLES)} corrected ESA tables.")
