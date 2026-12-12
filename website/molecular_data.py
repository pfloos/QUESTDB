"""Read QUESTDB molecular records and adapt them for table-based consumers."""

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path, PurePosixPath


NEUTRAL_COLLECTIONS = ("MAIN", "RAD", "CHROM", "BIO", "TM")
CHARGED_COLLECTIONS = ("core_IPs", "valence_IPs", "DIPs")
COLLECTIONS = NEUTRAL_COLLECTIONS + CHARGED_COLLECTIONS
NEUTRAL_DIRECTORY = PurePosixPath("data/json")
CHARGED_DIRECTORY = PurePosixPath("charged")
NEUTRAL_PROCESSES = {"vertical_excitation", "fluorescence"}
AVTZ = "aug-cc-pVTZ"
AVQZ = "aug-cc-pVQZ"
ENERGY_DECIMALS = {collection: 2 if collection == "core_IPs" else 3 for collection in COLLECTIONS}


def format_energy(value, digits=3):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=lambda _: None)


def remove_legacy_energy_display(record):
    """Discard only deterministically generated energy presentation strings."""
    digits = ENERGY_DECIMALS[record["collection"]]
    for transition in record["transitions"]:
        for item in transition["references"] + transition["results"]:
            if "printed_value" not in item:
                continue
            if item["observable"] != "energy" or item["value"] is None or item["printed_value"] != format_energy(item["value"], digits):
                raise ValueError(f"Non-redundant printed energy at {transition['id']}; review source before migrating")
            del item["printed_value"]
    return record


def normalized_molecule(value):
    """Expand a state-centric molecular record for the established table/validation code."""
    if isinstance(value, dict) and value.get("schema_version") == 3 and "source_schema" in value:
        from molecular_v3 import to_v2
        record = to_v2(value)
        if value.get("schema_revision") == 0:
            remove_legacy_energy_display(record)
        return record
    return value


def read_molecule(path):
    return normalized_molecule(read_json(path))


def collection_path(collection):
    """Return the repository-relative directory of a molecular collection."""
    if collection in NEUTRAL_COLLECTIONS:
        return NEUTRAL_DIRECTORY / collection
    if collection in CHARGED_COLLECTIONS:
        return CHARGED_DIRECTORY / collection
    raise ValueError(f"Unknown molecular collection: {collection}")


def molecular_paths(root, collections=COLLECTIONS):
    for group in sorted(collections):
        yield from sorted((root / collection_path(group)).glob("*.json"))


def molecular_documents(root):
    """Read the maintained collection files, including newly added molecules."""
    for path in molecular_paths(root):
        record = read_json(path)
        expected = collection_path(record["collection"]) / f"{record['molecule_id']}.json"
        if record.get("schema_version") != 3 or path.relative_to(root) != expected:
            raise ValueError(f"{path}: molecular identity differs from filename")
        yield normalized_molecule(record)


def state_transitions(record):
    """Yield the excited or ionized state for each transition."""
    states = {state["id"]: state for state in record["states"]}
    for transition in record["transitions"]:
        endpoint = "initial_state_id" if transition["process"] == "fluorescence" else "final_state_id"
        yield states[transition[endpoint]], transition


def workbook_measurement(item):
    return item.get("source", {}).get("path", "").startswith("data/xlsx/")


def curated(items):
    return (item for item in items if not workbook_measurement(item) and not item.get("multireference_variant"))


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
    """Project the established wide neutral table from curated molecular values."""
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


def valence_references(root, bases):
    """Yield each valence reference vector with its original source identity."""
    for path in molecular_paths(root, ("valence_IPs",)):
        record = read_molecule(path)
        for state, transition in state_transitions(record):
            source = state["source"]
            references = {item["basis"]: item["value"] for item in transition["references"] if item["method"] == "sCI"}
            yield transition["id"], dict(path=source["path"], sector=source["sector"],
                                         root=source["root"], values=[references.get(basis) for basis in bases])
