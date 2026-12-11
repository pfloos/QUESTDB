"""Generate versioned molecular data alongside QUESTDB's existing exports."""
import json
import re
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from zipfile import ZIP_DEFLATED, ZipFile

from validation import validate_molecule
from molecular_data import ENERGY_DECIMALS, curated, format_energy, state_transitions, workbook_measurement
from notation import state_notation
from property_publication import consolidate_property_sources

BASIS = re.compile(r"(?:[dt]?AV[DTQ56]Z|A[DTQ56]Z|(?:[dt]-)?aug-cc-pC?V[DTQ56]Z|cc-pV[DTQ56]Z|6-31\+G\(d\)|6-31\+G\*)", re.I)


# Source headers with unambiguous missing punctuation or a missing G.
BASIS_ALIASES = dict.fromkeys(("6-31+(d)", "6-31+gd)", "6-31+g(d"), "6-31+G*")


def basis_name(label):
    if label.casefold() in BASIS_ALIASES:
        return BASIS_ALIASES[label.casefold()]
    shorthand = re.fullmatch(r"A([DTQ56]Z)", label, re.I)
    if shorthand:
        label = "AV" + shorthand[1]
    match = re.fullmatch(r"([dt]?)AV([DTQ56]Z)", label, re.I)
    if match:
        prefix, cardinal = match.groups()
        return (prefix.lower() + "-" if prefix else "") + "aug-cc-pV" + cardinal.upper()
    if label.casefold() == "6-31+g(d)":
        return "6-31+G*"
    return re.sub(r"(?i)p(c?v[dtq56]z)$", lambda m: "p" + m[1].upper(), label)


def split_level(label, default=None):
    if not isinstance(label, str):
        return None, default
    method, sep, basis = label.strip().rpartition("/")
    basis = basis.strip()
    if sep and (BASIS.fullmatch(basis) or basis.casefold() in BASIS_ALIASES):
        return method.strip(), basis_name(basis)
    return label.strip(), default


METHOD_ALIASES = {
    "CASPT2 (NOIPEA)": "CASPT2 (No IPEA)", "CASPT2 NOIPEA": "CASPT2 (No IPEA)",
    "CASPT3 (NOIPEA)": "CASPT3 (No IPEA)", "CASPT3 NOIPEA": "CASPT3 (No IPEA)",
}


def measurement(kind, value, unit, source, method=None, basis=None, **extra):
    method = METHOD_ALIASES.get(method, method)
    if kind == "energy" and isinstance(value, (int, float)):
        if method and "ADC(2.5)" in method:
            value = float(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        extra["printed_value"] = format_energy(value)
    return dict(observable=kind, value=value, unit=unit, method=method, basis=basis, source=source, **extra)


def refresh_property_sources(item):
    """Leave workbook citations to be regenerated from the current workbook."""
    if not item.get("additional_sources"):
        return item
    updated = {key: value for key, value in item.items() if key != "additional_sources"}
    citations = [source for source in item["additional_sources"] if not workbook_measurement({"source": source})]
    if citations:
        updated["additional_sources"] = citations
    return updated


def write_structured(assets, records, revision, retired_sources, detailed=None, valence_annotations=None):
    """Package the maintained records, refreshing linked workbook measurements."""
    target = assets / "v2"
    target.mkdir(exist_ok=True)
    counts = defaultdict(int)
    properties = defaultdict(dict)
    summary = defaultdict(int)
    files = []
    with ZipFile(target / "QUESTDB-v2.zip", "w", ZIP_DEFLATED) as archive:
        for record in records:
            collection = record["collection"]
            for state, transition in state_transitions(record):
                if valence_annotations is not None and collection == "valence_IPs":
                    annotation = valence_annotations[transition["id"]]
                    multiplicity = annotation["multiplicity"]
                    label = annotation["electronic_state_label"]
                    state["source"]["label"] = label
                    state.update(state_notation(label, multiplicity), multiplicity=multiplicity,
                                 symmetry=annotation["symmetry"], configuration=annotation["configuration"],
                                 assignment_source=annotation["source"],
                                 source_label_review_notes=annotation["source_label_review_notes"])
                if detailed is not None:
                    state["properties"] = [refresh_property_sources(item) for item in curated(state["properties"])]
                    for key in ("references", "results", "properties"):
                        transition[key] = [item for item in transition[key] if not workbook_measurement(item)]
                    transition["properties"] = [refresh_property_sources(item) for item in transition["properties"]]
                    for item in detailed.get(transition["id"], []):
                        if item["observable"] == "energy":
                            key = "references" if item["method"] == "TBE" else "results"
                            transition[key].append(item)
                        elif item["observable"] == "oscillator_strength":
                            transition["properties"].append(item)
                        else:
                            state["properties"].append(item)
                state["properties"] = consolidate_property_sources(state["properties"])
                transition["properties"] = consolidate_property_sources(transition["properties"])
                for item in transition["references"] + transition["results"]:
                    if item["observable"] == "energy" and item["value"] is not None:
                        item["printed_value"] = format_energy(item["value"], ENERGY_DECIMALS[collection])
                items = state["properties"] + transition["properties"]
                if items:
                    for item in items:
                        summary[item["observable"]] += 1
                    linked_items = []
                    for item in items:
                        if item["source"].get("path") in retired_sources["file_sha256"]:
                            item = {**item, "sourceRevision": retired_sources["revision"]}
                        linked_items.append(item)
                    properties[collection][transition["id"]] = linked_items
            validate_molecule(record)
            counts[collection] += len(record["transitions"])
            path = f"{collection}/{record['molecule_id']}.json"
            archive.writestr(path, json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2))
            files.append(path)
        index = dict(schema_version=2, schema_revision=1, revision=revision, transitions=dict(counts),
                     files=files, property_counts=dict(summary))
        archive.writestr("manifest.json", json.dumps(index, indent=2))
    index["property_files"] = sorted(properties)
    for group, items in properties.items():
        (target / f"{group}-properties.json").write_text(json.dumps(items, ensure_ascii=False, allow_nan=False))
    (target / "manifest.json").write_text(json.dumps(index, indent=2))
    return index
