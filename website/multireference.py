"""Read the group's multireference tables and integrate the reviewed copper rows."""

import json
import re
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile

WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
SYMBOLS = {
    "F032": "2", "F044": "Δ", "F046": "Φ", "F050": "Π",
    "F053": "Σ", "F070": "π", "F073": "σ",
}
PRIVATE_SYMBOLS = str.maketrans({chr(int(code, 16)): symbol for code, symbol in SYMBOLS.items()})
ENERGY = re.compile(r"([-−]?\d+\.\d+)\s*([a-z,]*)")
TUPLE = re.compile(r"\(([\d,\s]+)\)\s*([a-z]*)")
CAS = re.compile(r"((?:(?:X?MS)-)?(?:CAS)?PT[23])(C)?(NOIPEA|IPEA)?")
CORE = re.compile(r"\s*\((\d+) core\)")
LABELED_COUNTS = re.compile(r"\(([^()]*:[^()]*)\)\s*([a-z]*)")
LEVEL_SHIFT = re.compile(r"level shift(?:\s+of|\s*=)\s*(\d+\.\d+)\s*a\.?u\.?", re.I)
ACTIVE_SIZE = re.compile(r"\((\d+)e,\s*(\d+)o\)")
FOOTNOTE = re.compile(r"(?:^|(?<=\.))\s*([a-z])\s+(?=[A-Z])")
COPPER_STATES = {
    # IDs in DOCX order, checked by state, orbital character and CASPT2 energy.
    "CuCl": (
        "0616d5bbe60f78b9e3ac", "6cf75b1f2b237136ca4a", "3752b3b877ce95f09e25",
        "5c225754d56c6a8ba64a", "b59808cdd3017a545881", "c21dd292f04fda63f9b7",
    ),
    "CuH": (
        "056da7772900162f199b", "f388ed9c8d92eec4fd1e", "78d53388e3ea50301840",
        "6abc1902940975c6912e", "6d9fd1db77e85aee9a71", "b43ea5ead4e4d3b1d373",
        "c4b071dc5c287f817ae4", "404a82f885b9e143de29", "82673597b780282fa54c",
    ),
}


def paragraph_text(paragraph):
    parts = []
    for node in paragraph.iter():
        if node.tag in {WORD + "t", MATH + "t"}:
            parts.append((node.text or "").translate(PRIVATE_SYMBOLS))
        elif node.tag == WORD + "sym":
            code = node.get(WORD + "char").upper()
            parts.append(SYMBOLS[code])
        elif node.tag == WORD + "br":
            parts.append("\n")
    return "".join(parts).strip()


def cell_lines(cell):
    return [line for p in cell.findall(WORD + "p") for line in paragraph_text(p).splitlines() if line]


def settings_column(header):
    core = CORE.search(header)
    method = re.sub(r"\s+", "", CORE.sub("", header))
    method, note = re.fullmatch(r"([A-Z0-9-]+)([a-z]*)", method).groups()
    column = {"header": header, "method": method}
    if note:
        column["footnote"] = note
    if core:
        column["frozen_core_orbitals"] = int(core[1])
    if cas := CAS.fullmatch(method):
        column["method"] = {"MS-PT2": "MS-CASPT2", "XMS-PT2": "XMS-CASPT2"}.get(cas[1], cas[1])
        if cas[2]:
            column["core_correlation_variant"] = True
        if cas[3]:
            column["ipea_enabled"] = cas[3] == "IPEA"
    return column


def symmetry_counts(lines, irreps):
    counts = []
    for line in lines:
        for match in TUPLE.finditer(line):
            values = [int(value) for value in match[1].split(",")]
            if len(values) != len(irreps):
                continue
            entry = {"counts": dict(zip(irreps, values))}
            if match[2]:
                entry["footnote"] = match[2]
            counts.append(entry)
        for match in LABELED_COUNTS.finditer(line):
            labeled = dict(field.split(":") for field in match[1].split(","))
            entry = {"counts": {label.strip(): int(value) for label, value in labeled.items()}}
            if match[2]:
                entry["footnote"] = match[2]
            counts.append(entry)
    return counts


def energy_cell(lines):
    values = []
    for line in lines:
        entry = {"source_text": line}
        if value := ENERGY.fullmatch(line):
            entry.update(value=float(value[1].replace("−", "-")), printed_value=value[1])
            if value[2]:
                entry["footnotes"] = list(value[2].replace(",", ""))
        values.append(entry)
    return values


def read_table(table, caption):
    header, *body = [
        [cell_lines(cell) for cell in row.findall(WORD + "tc")]
        for row in table.findall(WORD + "tr")
    ]
    state, active, average, *methods = [" ".join(lines) for lines in header]
    active_irreps = active.split("(")[1].rstrip(")").split(",")
    average_irreps = average.split("(")[1].rstrip(")").split(",")
    basis = re.search(r"/(aug-cc-pV[DT]Z)", caption)[1]
    result = {"caption": caption, "basis": basis, "unit": "eV", "notes": [],
              "columns": [settings_column(method) for method in methods], "rows": []}
    for number, (label, active_space, state_average, *energies) in enumerate(body, 2):
        if len(energies) != len(methods):
            raise ValueError(f"{caption}, row {number}: unexpected number of cells")
        result["rows"].append({
            "row": number, "state": " ".join(label),
            "active_space": symmetry_counts(active_space, active_irreps),
            "state_average": symmetry_counts(state_average, average_irreps),
            "active_space_text": active_space, "state_average_text": state_average,
            "energies": [energy_cell(cell) for cell in energies],
        })
    return result


def read_document(root, path):
    with ZipFile(path) as archive:
        body = ElementTree.fromstring(archive.read("word/document.xml")).find(WORD + "body")
    result = {"source": {"path": path.relative_to(root).as_posix()}, "tables": []}
    caption = ""
    for element in body:
        if element.tag == WORD + "p":
            paragraph = paragraph_text(element)
            if paragraph.startswith("Table"):
                caption = paragraph
            elif paragraph and result["tables"]:
                result["tables"][-1]["notes"].append(paragraph)
        elif element.tag == WORD + "tbl":
            result["tables"].append(read_table(element, caption))
    for table in result["tables"]:
        notes = " ".join(table["notes"])
        markers = list(FOOTNOTE.finditer(notes))
        table["footnotes"] = {
            match[1]: notes[match.end():end].strip()
            for match, end in zip(markers, [m.start() for m in markers[1:]] + [len(notes)])
        }
        table["footnote_settings"] = {}
        for label, note in table["footnotes"].items():
            settings = {}
            if shift := LEVEL_SHIFT.search(note):
                settings["level_shift_hartree"] = float(shift[1])
            if size := ACTIVE_SIZE.search(note):
                settings.update(active_electrons=int(size[1]), active_orbitals=int(size[2]))
            if settings:
                table["footnote_settings"][label] = settings
    return result


def copper_calculations(root, record):
    molecule = record["molecule_id"]
    path = root / "data/cas/docx" / f"{molecule.lower()}_mrpt.docx"
    document = read_document(root, path)
    states = COPPER_STATES[molecule]
    transitions = {item["id"]: item for item in record["transitions"]}
    if transitions.keys() != set(states):
        raise ValueError(f"{molecule}: the reviewed transition IDs have changed")
    if [t["basis"] for t in document["tables"]] != ["aug-cc-pVTZ", "aug-cc-pVDZ"]:
        raise ValueError(f"{molecule}: the reviewed basis tables have changed")
    labels = {state["id"]: state["label"] for state in record["states"]}
    for number, table in enumerate(document["tables"], 1):
        for state_id, row in zip(states, table["rows"], strict=True):
            source_term = re.match(r"[13][ΣΠΔ]\+?", row["state"])[0]
            term = source_term.translate(str.maketrans({"Σ": r"\Sigma", "Π": r"\Pi", "Δ": r"\Delta"}))
            if labels[state_id] != "^" + term.replace("+", "^+"):
                raise ValueError(f"{molecule}: unexpected state at row {row['row']}: {row['state']}")
            transition = transitions[state_id]
            basis = table["basis"]
            for index, (column, cell) in enumerate(zip(table["columns"], row["energies"], strict=True), 4):
                value, = cell
                method = column["method"]
                settings = {}
                if "ipea_enabled" in column:
                    ipea = column["ipea_enabled"]
                    settings["ipea_shift_hartree"] = 0.25 if ipea else 0.0
                    settings["level_shift_hartree"] = 0.3
                    if column.get("core_correlation_variant"):
                        method += " (5 frozen core orbitals)" if ipea else " (No IPEA, 5 frozen core orbitals)"
                    elif not ipea:
                        method += " (No IPEA)"
                if "frozen_core_orbitals" in column:
                    settings["frozen_core_orbitals"] = column["frozen_core_orbitals"]
                # CuCl/AVDZ reports two references in order: CASSCF (a) and PT2 (b).
                space_index = int(len(row["active_space"]) == 2 and column["method"] != "CASSCF")
                active = row["active_space"][space_index]
                space_label = active.get("footnote", "a")
                space_note = table["footnotes"][space_label]
                electrons, orbitals = map(int, ACTIVE_SIZE.search(space_note).groups())
                if sum(active["counts"].values()) != orbitals:
                    raise ValueError(f"{molecule} {basis}: inconsistent active space")
                settings["active_space"] = {"electrons": electrons, "orbitals": orbitals,
                                            "orbitals_by_irrep": active["counts"], "description": space_note}
                settings["state_average_by_irrep"] = row["state_average"][space_index]["counts"]
                if "frozen_core_orbitals" in column:
                    settings["frozen_core_description"] = table["footnotes"][column["footnote"]]
                locator = {**document["source"], "table": number, "row": row["row"],
                           "column": index, "label": row["state"], "method_header": column["header"]}
                yield transition, method, basis, value, settings, locator


def integrate_copper(root, records):
    for record in records:
        if record["collection"] != "TM" or record["molecule_id"] not in COPPER_STATES:
            continue
        for transition, method, basis, value, settings, locator in copper_calculations(root, record):
            results = transition["results"]
            workbook_alias = "NEVPT2" if method == "PC-NEVPT2" else method
            existing = [item for item in results if item["method"] == method and item["basis"] == basis
                        and not item["source"]["path"].endswith(".xlsx")]
            workbook = [item for item in results if item["method"] == workbook_alias and item["basis"] == basis
                        and item["source"]["path"].endswith(".xlsx")]
            for item in existing + workbook:
                if abs(item["value"] - value["value"]) > 0.0005:
                    raise ValueError(f"{locator}: value disagrees with {item['source']}")
            if existing:
                item, = existing
                if item["source"] != locator:
                    item["multireference_source"] = locator
            else:
                item = {"observable": "energy", "value": value["value"], "unit": "eV", "method": method,
                        "basis": basis, "source": locator, "printed_value": value["printed_value"]}
                results.append(item)
            item["settings"] = settings


def publish_multireference(root, target):
    from mr_crosswalk import read_crosswalk
    ledger = read_crosswalk(root)
    assignments = {(row["path"], row["table"], row["row"]): row for row in ledger["rows"]}
    directory = root / "data/cas/docx"
    documents = sorted(directory.glob("*_mrpt.docx"))
    if not documents:
        raise ValueError("No multireference source documents")
    with ZipFile(target / "QUESTDB-multireference.zip", "w", ZIP_DEFLATED) as archive:
        for path in documents:
            document = read_document(root, path)
            for table_no, table in enumerate(document["tables"], 1):
                for row in table["rows"]:
                    assignment = assignments[(document["source"]["path"], table_no, row["row"])]
                    row["assignment_status"] = assignment["status"]
                    if assignment["status"] == "matched":
                        row["transition_id"] = assignment["assignment"]["state_id"]
                        row["collection"] = assignment["assignment"]["collection"]
                        row["molecule_id"] = assignment["assignment"]["molecule"]
            archive.writestr(path.stem + ".json", json.dumps(document, ensure_ascii=False, indent=2) + "\n")
        archive.write(root / "data/cas/README.md", "README.md")
