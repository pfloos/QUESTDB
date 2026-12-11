"""Build a state-centric, reversible molecular JSON export from validated v2 records."""

from copy import deepcopy
import json
from zipfile import ZIP_DEFLATED, ZipFile

from jsonschema import Draft202012Validator


PROVENANCE_FIELDS = ("source", "additional_sources", "multireference_source")
LOCATOR_FIELDS = frozenset({
    "cell", "field", "column", "value_column", "original", "printed_value",
    "method_header", "method_header_cell", "method_label",
})
EXAMPLES = (
    "MAIN/water.json", "MAIN/formaldehyde.json", "MAIN/carbon_monoxide.json",
    "TM/CuH.json", "valence_IPs/water.json", "core_IPs/carbon_monoxide.json",
    "DIPs/water.json",
)
GREEK = {"Sigma": "Σ", "Pi": "Π", "Delta": "Δ", "Phi": "Φ", "Gamma": "Γ"}
SUPERSCRIPT = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def canonical_key(value):
    """Distinguish all supplied fields, including explicit nulls and settings."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


class Registry:
    """Intern equal JSON records under short, document-local keys."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.records = {}
        self.keys = {}

    def add(self, value):
        key = canonical_key(value)
        if key not in self.keys:
            identifier = f"{self.prefix}{len(self.records) + 1}"
            self.keys[key] = identifier
            self.records[identifier] = deepcopy(value)
        return self.keys[key]


class Registries:
    def __init__(self):
        self.contexts = Registry("context")
        self.locators = Registry("source")
        self.settings = Registry("settings")
        self.active_spaces = Registry("cas")
        self.state_averages = Registry("sa")

    def source(self, source):
        context = {key: value for key, value in source.items() if key not in LOCATOR_FIELDS}
        locator = {key: value for key, value in source.items() if key in LOCATOR_FIELDS}
        return self.locators.add({"context": self.contexts.add(context), **locator})

    def setting(self, settings):
        profile = deepcopy(settings)
        if "active_space" in profile:
            profile["active_space_ref"] = self.active_spaces.add(profile.pop("active_space"))
        if "state_average_by_irrep" in profile:
            profile["state_average_ref"] = self.state_averages.add(profile.pop("state_average_by_irrep"))
        return self.settings.add(profile)

    def source_registry(self):
        return {"contexts": self.contexts.records, "locators": self.locators.records}

    def settings_registry(self):
        return {"profiles": self.settings.records, "active_spaces": self.active_spaces.records,
                "state_averages": self.state_averages.records}


def display_label(state):
    """Use the reported quantum numbers to render a readable Unicode term."""
    symmetry = state.get("spatial_symmetry")
    if not symmetry or state.get("multiplicity") is None:
        return state["label"]
    symbol = GREEK.get(symmetry["symbol"], symmetry["symbol"])
    index = str(symmetry["index"]).translate(SUBSCRIPT) if symmetry["index"] is not None else ""
    parity = symmetry["inversion"] or ""
    reflection = (symmetry["reflection"] or "").translate(SUPERSCRIPT)
    primes = {0: "", 1: "′", 2: "″"}[symmetry["primes"]]
    root = f"{state['symmetry_root']} " if state["symmetry_root"] is not None else ""
    return root + str(state["multiplicity"]).translate(SUPERSCRIPT) + symbol + index + parity + reflection + primes


def pack_measurements(indexed, registries, defaults):
    """Coalesce only equal scientific payloads; retain each original provenance occurrence."""
    rows = {}
    for position, measurement in indexed:
        payload = {key: deepcopy(value) for key, value in measurement.items()
                   if key not in PROVENANCE_FIELDS and key not in defaults}
        if "settings" in payload:
            payload["settings_ref"] = registries.setting(payload.pop("settings"))
        signature = canonical_key(payload)
        if signature not in rows:
            rows[signature] = {**payload, "sources": []}
        citation = {"position": position, "source": registries.source(measurement["source"])}
        if "additional_sources" in measurement:
            citation["additional_sources"] = [registries.source(source)
                                              for source in measurement["additional_sources"]]
        if "multireference_source" in measurement:
            citation["multireference_source"] = registries.source(measurement["multireference_source"])
        rows[signature]["sources"].append(citation)
    return list(rows.values())


def pack_properties(items, registries):
    groups = {}
    for position, measurement in enumerate(items):
        groups.setdefault(measurement["observable"], []).append((position, measurement))
    properties = {}
    for observable, entries in groups.items():
        default = {"observable": observable}
        units = {measurement["unit"] for _, measurement in entries}
        group = {}
        if len(units) == 1:
            group["unit"] = next(iter(units))
            default["unit"] = group["unit"]
        group["measurements"] = pack_measurements(entries, registries, default)
        properties[observable] = group
    return properties


def pack_metadata(item, excluded, registries):
    metadata = {key: deepcopy(value) for key, value in item.items() if key not in excluded}
    if "source" in metadata:
        metadata["source_ref"] = registries.source(metadata.pop("source"))
    return metadata


def to_v3(record, geometry_registry):
    """Nest each uniquely owned transition in its benchmark electronic state."""
    if record["schema_version"] != 2:
        raise ValueError("Expected a v2 molecular document")
    registries = Registries()
    states = {}
    for old in record["states"]:
        state = pack_metadata(old, {"properties"}, registries)
        label = display_label(old)
        if label != old["label"]:
            state["label"] = label
            state["label_latex"] = old["label"]
        state["properties"] = pack_properties(old["properties"], registries)
        state["transitions"] = []
        states[state["id"]] = state
    geometry_ids = dict.fromkeys(state.get("geometry_id") for state in record["states"]
                                if state.get("geometry_id") is not None)
    for position, old in enumerate(record["transitions"]):
        transition = pack_metadata(old, {"initial_state_id", "final_state_id", "references",
                                         "results", "properties"}, registries)
        transition["from"] = old["initial_state_id"]
        transition["to"] = old["final_state_id"]
        transition["position"] = position
        defaults = {"observable": "energy", "unit": "eV"}
        for measurement in old["references"] + old["results"]:
            if any(measurement[key] != value for key, value in defaults.items()):
                raise ValueError(f"Unexpected energy measurement: {measurement}")
        transition["energies"] = {
            "unit": "eV",
            "references": pack_measurements(enumerate(old["references"]), registries, defaults),
            "calculations": pack_measurements(enumerate(old["results"]), registries, defaults),
        }
        transition["properties"] = pack_properties(old["properties"], registries)
        owner = transition["from"] if old["process"] == "fluorescence" else transition["to"]
        states[owner]["transitions"].append(transition)
        if old["geometry_id"] is not None:
            geometry_ids[old["geometry_id"]] = None
    metadata = {key: deepcopy(value) for key, value in record.items()
                if key not in {"schema_version", "schema_revision", "states", "transitions"}}
    return {
        "schema_version": 3,
        "schema_revision": 0,
        **metadata,
        "geometries": {key: deepcopy(geometry_registry[key]) for key in geometry_ids},
        "states": list(states.values()),
        "calculation_settings": registries.settings_registry(),
        "source_registry": registries.source_registry(),
        "source_schema": {"version": record["schema_version"], "revision": record["schema_revision"]},
    }


def restore_source(identifier, registry):
    locator = deepcopy(registry["locators"][identifier])
    context = registry["contexts"][locator.pop("context")]
    return {**deepcopy(context), **locator}


def restore_settings(identifier, registry):
    settings = deepcopy(registry["profiles"][identifier])
    if "active_space_ref" in settings:
        settings["active_space"] = deepcopy(registry["active_spaces"][settings.pop("active_space_ref")])
    if "state_average_ref" in settings:
        settings["state_average_by_irrep"] = deepcopy(registry["state_averages"][settings.pop("state_average_ref")])
    return settings


def unpack_measurements(rows, defaults, record):
    indexed = []
    for row in rows:
        payload = {**defaults, **{key: deepcopy(value) for key, value in row.items() if key != "sources"}}
        if "settings_ref" in payload:
            payload["settings"] = restore_settings(payload.pop("settings_ref"), record["calculation_settings"])
        for citation in row["sources"]:
            source = record["source_registry"]
            measurement = {**deepcopy(payload), "source": restore_source(citation["source"], source)}
            if "additional_sources" in citation:
                measurement["additional_sources"] = [restore_source(ref, source) for ref in citation["additional_sources"]]
            if "multireference_source" in citation:
                measurement["multireference_source"] = restore_source(citation["multireference_source"], source)
            indexed.append((citation["position"], measurement))
    return indexed


def original_order(indexed):
    ordered = sorted(indexed, key=lambda item: item[0])
    if [position for position, _ in ordered] != list(range(len(ordered))):
        raise ValueError("Missing or duplicate original record position")
    return [item for _, item in ordered]


def unpack_properties(properties, record):
    indexed = []
    for observable, group in properties.items():
        defaults = {"observable": observable}
        if "unit" in group:
            defaults["unit"] = group["unit"]
        indexed.extend(unpack_measurements(group["measurements"], defaults, record))
    return original_order(indexed)


def unpack_metadata(item, excluded, record):
    metadata = {key: deepcopy(value) for key, value in item.items() if key not in excluded}
    if "source_ref" in metadata:
        metadata["source"] = restore_source(metadata.pop("source_ref"), record["source_registry"])
    return metadata


def to_v2(record):
    """Reconstruct the original v2 records, including array order and source roles."""
    if record["schema_version"] != 3:
        raise ValueError("Expected a v3 molecular document")
    metadata = {key: deepcopy(value) for key, value in record.items()
                if key not in {"schema_version", "schema_revision", "states", "geometries",
                               "calculation_settings", "source_registry", "source_schema"}}
    states, transitions = [], []
    for state in record["states"]:
        old = unpack_metadata(state, {"properties", "transitions", "label_latex"}, record)
        old["label"] = state.get("label_latex", state["label"])
        old["properties"] = unpack_properties(state["properties"], record)
        states.append(old)
        for transition in state["transitions"]:
            owner = transition["from"] if transition["process"] == "fluorescence" else transition["to"]
            if owner != state["id"]:
                raise ValueError(f"Transition {transition['id']} belongs in state {owner}")
            old = unpack_metadata(transition, {"position", "from", "to", "energies", "properties"}, record)
            old["initial_state_id"] = transition["from"]
            old["final_state_id"] = transition["to"]
            defaults = {"observable": "energy", "unit": transition["energies"]["unit"]}
            old["references"] = original_order(unpack_measurements(transition["energies"]["references"], defaults, record))
            old["results"] = original_order(unpack_measurements(transition["energies"]["calculations"], defaults, record))
            old["properties"] = unpack_properties(transition["properties"], record)
            transitions.append((transition["position"], old))
    return {"schema_version": record["source_schema"]["version"],
            "schema_revision": record["source_schema"]["revision"], **metadata,
            "states": states, "transitions": original_order(transitions)}


def readable_json(value, depth=0, width=140):
    """Indent the hierarchy while keeping short calculation rows on one line."""
    compact = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if not isinstance(value, (dict, list)) or len(compact) + 2 * depth <= width:
        return compact
    indent = "  " * depth
    child_indent = indent + "  "
    if isinstance(value, dict):
        parts = [child_indent + json.dumps(key, ensure_ascii=False) + ": " + readable_json(item, depth + 1, width)
                 for key, item in value.items()]
        return "{\n" + ",\n".join(parts) + "\n" + indent + "}"
    parts = [child_indent + readable_json(item, depth + 1, width) for item in value]
    return "[\n" + ",\n".join(parts) + "\n" + indent + "]"


def measurement_counts(record):
    groups = []
    for state in record["states"]:
        groups.extend(group["measurements"] for group in state["properties"].values())
        for transition in state["transitions"]:
            groups.extend(transition["energies"][key] for key in ("references", "calculations"))
            groups.extend(group["measurements"] for group in transition["properties"].values())
    rows = sum(len(group) for group in groups)
    occurrences = sum(len(row["sources"]) for group in groups for row in group)
    return {"measurements": rows, "source_occurrences": occurrences}


def publish_v3(assets, schema_path, geometry_registry):
    """Publish and round-trip check every molecular document in the v2 archive."""
    target = assets / "v3"
    target.mkdir(exist_ok=True)
    schema = json.loads(schema_path.read_text())
    validator = Draft202012Validator(schema)
    (target / "molecule.schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    examples = target / "examples"
    examples.mkdir(exist_ok=True)
    with ZipFile(assets / "v2/QUESTDB-v2.zip") as original, ZipFile(
            target / "QUESTDB-v3.zip", "w", ZIP_DEFLATED) as archive:
        v2_index = json.loads(original.read("manifest.json"))
        statistics = {}
        for path in v2_index["files"]:
            source = original.read(path)
            v2 = json.loads(source)
            v3 = to_v3(v2, geometry_registry)
            validator.validate(v3)
            payload = readable_json(v3) + "\n"
            decoded = json.loads(payload)
            # Compare full values, metadata, sources and ordering, not just energies.
            if canonical_key(to_v2(decoded)) != canonical_key(v2):
                raise ValueError(f"Lossy molecular v3 conversion: {path}")
            stats = measurement_counts(decoded)
            statistics[path] = {**stats, "v2_bytes": len(source), "v3_bytes": len(payload.encode("utf-8")),
                                "v2_lines": len(source.splitlines()), "v3_lines": len(payload.splitlines())}
            archive.writestr(path, payload)
            if path in EXAMPLES:
                (examples / path.replace("/", "-")).write_text(payload, encoding="utf-8")
        if not set(EXAMPLES) <= statistics.keys():
            raise ValueError("Missing representative v3 examples")
        index = {"schema_version": 3, "schema_revision": 0, "revision": v2_index["revision"],
                 "files": v2_index["files"], "transitions": v2_index["transitions"],
                 "property_counts": v2_index["property_counts"], "statistics": statistics,
                 "totals": {key: sum(item[key] for item in statistics.values())
                            for key in ("measurements", "source_occurrences", "v2_bytes", "v3_bytes",
                                        "v2_lines", "v3_lines")}}
        archive.writestr("manifest.json", json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    (target / "manifest.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(statistics)} molecular v3 round trips; {index['totals']}")
    return index
