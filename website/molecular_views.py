"""Publish website indexes from the maintained molecular documents."""

from collections import defaultdict
import json
from pathlib import Path

from molecular_data import AVTZ, AVQZ, NEUTRAL_PROCESSES, collection_path, curated, excitation_fields, source_field, state_transitions


def collection_rows(records):
    """Project the flat website rows without opening the historical JSON."""
    rows = defaultdict(list)
    for record in records:
        group = record["collection"]
        document_path = str(collection_path(group) / f"{record['molecule_id']}.json")
        for state, transition in state_transitions(record):
            source = state["source"]
            base = {
                "collection": group, "moleculeId": record["molecule_id"], "name": record["name"],
                "formula": record["formula"], "stateId": transition["id"], "source": document_path,
                "originalSource": source.get("path"), "geometryId": transition["geometry_id"],
                "spin": state["multiplicity"],
            }
            if transition["process"] in NEUTRAL_PROCESSES:
                rows[group].append(neutral_view(record, state, transition, base))
            else:
                for item in transition["references"] + transition["results"]:
                    rows[group].append(charged_view(state, transition, item, base))
    for group, group_rows in rows.items():
        group_rows.sort(key=lambda row: (row["name"].casefold(), row.get("root", 0)))
    return rows


def neutral_view(record, state, transition, base):
    fields = excitation_fields(record, state, transition)
    refs = {item["basis"]: item for item in curated(transition["references"]) if item["method"] == "TBE"}
    strength = next((item for item in curated(transition["properties"])
                     if item["observable"] == "oscillator_strength" and item["value"] is not None and item["value"] >= 0), {})
    return base | {
        "molecule": fields["Molecule"], "state": fields["State"], "displayStateLabel": state["label"],
        "occurrence": state["source"].get("occurrence", 1), "fields": fields,
        "curatedCalculations": [(item["method"], item["basis"], source_field(item), item["value"])
                                for item in curated(transition["results"])],
        "propertyRecords": state.get("property_records", []) + transition.get("property_records", []),
        "fluorescence": transition["process"] == "fluorescence", "strength": strength.get("value"),
        "strengthSource": source_field(strength) if strength else None,
        "energy": refs.get(AVTZ, {}).get("value"), "referenceQZ": refs.get(AVQZ, {}).get("value"),
        "safe": fields.get("Safe ? (~50 meV)"), "character": fields.get("V/R"),
        "type": transition["orbital_character"]["source_code"],
    }


def charged_view(state, transition, item, base):
    source = state["source"]
    row = base | {
        "molecule": Path(transition["benchmark_xyz"]).stem, "state": source["sector"], "root": source["root"],
        "benchmarkXyz": transition["benchmark_xyz"], "method": item["method"], "basis": item["basis"],
        "energy": item["value"], "weight": item.get("quasiparticle_weight"), "uncertainty": item.get("uncertainty"),
    }
    if "ionization" in state:
        row["coreTarget"] = state["ionization"]
        site = Path(source["path"]).stem.partition("_")[2]
        if site:
            row["site"] = site.capitalize()
    if "configuration" in state:
        row["electronicStateLabel"] = state["label"]
        row["stateDescription"] = {key: state[key] for key in ("configuration", "source_label_review_notes")}
        row["stateDescription"]["source"] = state["assignment_source"]
    if "settings" in item:
        row["settings"] = item["settings"]
    return row


def write_collection_indexes(assets, collections):
    collection_directory = assets / "v2/collections"
    collection_directory.mkdir(parents=True, exist_ok=True)
    for group, rows in collections.items():
        levels = {}
        descriptions = {}
        output = []
        for original in rows:
            row = original.copy()
            row.pop("originalSource", None)
            description = row.pop("stateDescription", None)
            if description is not None:
                descriptions[row["stateId"]] = description
            if "curatedCalculations" in row:
                calculations = row["curatedCalculations"]
                fields = dict(row["fields"])
                for _, _, field, _ in calculations:
                    fields.pop(field, None)
                row["fields"] = fields
                row["curatedCalculations"] = [
                    [levels.setdefault((method, basis, field), len(levels)), energy]
                    for method, basis, field, energy in calculations
                ]
            output.append(row)
        content = {"rows": output, "descriptions": descriptions, "levels": list(levels)}
        (collection_directory / f"{group}.json").write_text(
            json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8"
        )
