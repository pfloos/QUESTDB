"""Read QUESTDB molecular records and adapt them for table-based consumers."""

import json
from pathlib import Path


NEUTRAL_COLLECTIONS = ("MAIN", "RAD", "CHROM", "BIO", "TM")
NEUTRAL_PROCESSES = {"vertical_excitation", "fluorescence"}
AVTZ = "aug-cc-pVTZ"
AVQZ = "aug-cc-pVQZ"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=lambda _: None)


def molecular_documents(directory):
    """Read the maintained collection files, including newly added molecules."""
    directory = Path(directory)
    paths = sorted(path for group in (*NEUTRAL_COLLECTIONS, "core_IPs", "valence_IPs", "DIPs")
                   for path in (directory / group).glob("*.json"))
    for path in paths:
        record = read_json(path)
        expected = f"{record['collection']}/{record['molecule_id']}.json"
        if record.get("schema_version") != 2 or path.relative_to(directory).as_posix() != expected:
            raise ValueError(f"{path}: molecular identity differs from filename")
        yield record


def state_transitions(record):
    """Yield the excited or ionized state for each transition."""
    states = {state["id"]: state for state in record["states"]}
    for transition in record["transitions"]:
        endpoint = "initial_state_id" if transition["process"] == "fluorescence" else "final_state_id"
        yield states[transition[endpoint]], transition


def workbook_measurement(item):
    return item.get("source", {}).get("path", "").startswith("data/xlsx/")


def curated(items):
    return (item for item in items if not workbook_measurement(item))


def source_field(item):
    field = item.get("source", {}).get("field")
    if field:
        return field
    method, basis, observable = (item[key] for key in ("method", "basis", "observable"))
    if observable == "energy":
        if method == "TBE":
            return {AVTZ: "TBE/AVTZ", AVQZ: "TBE/AVQZ"}.get(basis, f"TBE/{basis}")
        return method if basis == AVTZ else f"{method}/{basis}"
    prefix = {"oscillator_strength": "f", "single_excitation_percent": "%T1"}.get(observable)
    return f"{prefix} [{method}/{basis}]" if prefix else None


def excitation_fields(record, state, transition):
    """Project the established wide neutral table from curated v2 values."""
    source = state.get("source", {})
    fields = dict(source.get("metadata", {}))
    fields.setdefault("Molecule", record["name"])
    fields.setdefault("State", source.get("label", state["label"]))
    fields["Spin"] = state["multiplicity"]
    if state.get("character"):
        fields["V/R"] = {"valence": "V", "rydberg": "R", "mixed": "M"}[state["character"]]
    code = transition.get("orbital_character", {}).get("source_code")
    if code is not None:
        fields.setdefault("Type", code)
    for item in curated(transition["references"] + transition["results"] + state["properties"] + transition["properties"]):
        field = source_field(item)
        if field:
            fields[field] = item["value"]
        if item["method"] == "TBE" and item["basis"] == AVTZ:
            if "Method (all in RO)" not in fields and item.get("construction"):
                fields.setdefault("Method", item["construction"])
            if item.get("safe") is not None:
                fields["Safe ? (~50 meV)"] = "Y" if item["safe"] else "N"
    return fields


def valence_references(directory, bases):
    """Yield each valence reference vector with its original source identity."""
    for path in sorted((Path(directory) / "valence_IPs").glob("*.json")):
        record = read_json(path)
        for state, transition in state_transitions(record):
            source = state["source"]
            references = {item["basis"]: item["value"] for item in transition["references"] if item["method"] == "sCI"}
            yield transition["id"], dict(path=source["path"], sector=source["sector"],
                                         root=source["root"], values=[references.get(basis) for basis in bases])
