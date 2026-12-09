"""Publish compact website indexes from the versioned molecular documents."""

from collections import defaultdict
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile


NEUTRAL_PROCESSES = {"vertical_excitation", "fluorescence"}
AVTZ = "aug-cc-pVTZ"
AVQZ = "aug-cc-pVQZ"


def workbook_measurement(item):
    return item["source"]["path"].startswith("data/xlsx/")


def collection_views(directory, assets, source_rows, revision, archive_is_fresh):
    """Project the committed v2 data, retaining legacy source-display metadata."""
    index = json.loads((directory / "manifest.json").read_text())
    target = assets / "v2"
    collection_directory = target / "collections"
    collection_directory.mkdir(parents=True, exist_ok=True)
    records = defaultdict(list)
    summaries = defaultdict(list)
    properties = defaultdict(dict)
    descriptions = {}
    counts = defaultdict(int)
    legacy_order = {}
    legacy = {}
    for group, rows in source_rows.items():
        for position, row in enumerate(rows):
            key = row_key(row)
            legacy_order[key] = position
            legacy[key] = row
    if sum(map(len, source_rows.values())) != len(legacy):
        raise ValueError("Duplicate legacy collection row identity")

    archive = None if archive_is_fresh else ZipFile(target / "QUESTDB-v2.zip", "w", ZIP_DEFLATED)
    try:
        for path in index["files"]:
            payload = (directory / path).read_bytes()
            if hashlib.sha256(payload).hexdigest() != index["file_sha256"][path]:
                raise ValueError(f"{path}: regenerate molecular JSON before building the website")
            record = json.loads(payload)
            if archive:
                archive.writestr(path, payload.rstrip(b"\n"))
            group = record["collection"]
            states = {state["id"]: state for state in record["states"]}
            for transition in record["transitions"]:
                sid = transition["id"]
                state = states[sid]
                measurements = state["properties"] + transition["properties"]
                if measurements:
                    properties[group][sid] = measurements
                counts[group] += 1
                if transition["process"] in NEUTRAL_PROCESSES:
                    records[group].append(transition)
                    original = legacy.pop((group, sid))
                    summaries[group].append(neutral_view(record, state, transition, original))
                else:
                    if state.get("configuration"):
                        descriptions[sid] = {key: state[key] for key in ("configuration", "source_label_review_notes")}
                        descriptions[sid]["source"] = state["assignment_source"]
                    for item in transition["references"] + transition["results"]:
                        original = legacy.pop((group, sid, item["method"], item["basis"]))
                        summaries[group].append(charged_view(record, state, transition, item, original))
        if legacy or dict(counts) != index["transitions"]:
            raise ValueError("Molecular collection coverage changed. Regenerate data/molecular before building.")
        if archive:
            archive.writestr("manifest.json", json.dumps({
                key: index[key] for key in ("schema_version", "schema_revision", "files", "transitions", "property_counts")
            } | {"revision": revision}, indent=2))
    except KeyError as error:
        raise ValueError("Molecular and source row identities differ. Regenerate data/molecular before building.") from error
    finally:
        if archive:
            archive.close()

    for group, rows in summaries.items():
        levels = {}
        rows.sort(key=lambda row: (row["name"].casefold(), legacy_order[row_key(row)]))
        for row in rows:
            if "curatedCalculations" in row:
                row["curatedCalculations"] = [
                    [levels.setdefault((method, basis, field), len(levels)), energy]
                    for method, basis, field, energy in row["curatedCalculations"]
                ]
        shared = descriptions if group == "valence_IPs" else {}
        write_index(collection_directory / f"{group}.json",
                    {"rows": rows, "descriptions": shared, "levels": list(levels)})
    for group, items in properties.items():
        write_index(target / f"{group}-properties.json", items)
    return summaries, records, sorted(properties)


def row_key(row):
    key = row["collection"], row["stateId"]
    return key if "fields" in row else (*key, row["method"], row["basis"])


def write_index(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def common_view(record, state, transition, original):
    row = {key: original[key] for key in ("molecule", "paper", "revisions", "geometryNote") if key in original}
    return row | {
        "collection": record["collection"], "moleculeId": record["molecule_id"], "name": record["name"],
        "formula": record["formula"], "stateId": transition["id"], "source": state["source"]["path"],
        "geometryId": transition["geometry_id"], "spin": state["multiplicity"],
    }


def neutral_view(record, state, transition, original):
    row = common_view(record, state, transition, original)
    refs = {item["basis"]: item for item in transition["references"] if not workbook_measurement(item)}
    tbe = refs.get(AVTZ, {})
    # Retain literal source labels and flags for the source-details panel. Values
    # exposed as calculations, references or properties come from v2 measurements.
    fields = {key: value for key, value in original["fields"].items()
              if key in {"Size", "Group", "Spin"} or not isinstance(value, (int, float))}
    calculations = []
    for item in transition["results"]:
        if workbook_measurement(item):
            continue
        calculations.append([item["method"], item["basis"], item["source"]["field"], item["value"]])
    strength = None
    strength_source = None
    for item in state["properties"] + transition["properties"]:
        if workbook_measurement(item):
            continue
        field = item["source"]["field"]
        fields[field] = item["value"]
        if item["observable"] == "oscillator_strength" and strength is None and item["value"] >= 0:
            strength, strength_source = item["value"], field
    for item in refs.values():
        fields[item["source"]["field"]] = item["value"]
    return row | {
        "state": state["source"]["label"], "displayStateLabel": state["label"],
        "occurrence": state["source"]["occurrence"], "fields": fields, "curatedCalculations": calculations,
        "fluorescence": transition["process"] == "fluorescence", "strength": strength, "strengthSource": strength_source,
        "energy": tbe.get("value"), "referenceQZ": refs.get(AVQZ, {}).get("value"),
        "safe": {True: "Y", False: "N"}.get(tbe.get("safe")),
        "character": {"valence": "V", "rydberg": "R", "mixed": "M"}.get(state["character"]),
        "type": transition["orbital_character"]["source_code"],
    }


def charged_view(record, state, transition, item, original):
    row = common_view(record, state, transition, original)
    if "site" in original:
        row["site"] = original["site"]
    if "ionization" in state:
        row["coreTarget"] = state["ionization"]
    if "configuration" in state:
        row["electronicStateLabel"] = state["label"]
    if "settings" in item:
        row["settings"] = item["settings"]
    return row | {
        "state": state["source"]["sector"], "root": state["source"]["root"],
        "benchmarkXyz": transition["benchmark_xyz"], "method": item["method"], "basis": item["basis"],
        "energy": item["value"], "weight": item.get("quasiparticle_weight"), "uncertainty": item.get("uncertainty"),
    }
