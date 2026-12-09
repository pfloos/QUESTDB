"""Generate versioned molecular data alongside QUESTDB's existing exports."""
import json
import re
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from charged_metadata import core_targets
from notation import state_notation, transition_character
from validation import validate_molecule

BASIS = re.compile(r"(?:[dt]?AV[DTQ56]Z|A[DTQ56]Z|(?:[dt]-)?aug-cc-pC?V[DTQ56]Z|cc-pV[DTQ56]Z|6-31\+G\(d\)|6-31\+G\*)", re.I)


def basis_name(label):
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
    if sep and BASIS.fullmatch(basis.strip()):
        return method.strip(), basis_name(basis.strip())
    return label.strip(), default


def measurement(kind, value, unit, source, method=None, basis=None, **extra):
    if kind == "energy" and isinstance(value, (int, float)):
        if method and "ADC(2.5)" in method:
            value = float(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        extra["printed_value"] = f"{value:.3f}"
    return dict(observable=kind, value=value, unit=unit, method=method, basis=basis, source=source, **extra)


def neutral_state(row, source, reference_charge=0):
    fields = row["fields"]
    state = {
        "id": row["stateId"], "label": row["state"].strip(), "multiplicity": row["spin"],
        "character": {"V": "valence", "R": "rydberg", "M": "mixed"}.get(row["character"]),
        "transition_type": (row["type"] or "").strip() or None,
        "geometry_id": row.get("geometryId"), "charge": reference_charge,
        "source": dict(source, label=row["state"].strip(), occurrence=row["occurrence"]), "properties": [],
    }
    state.update(state_notation(row["state"], row["spin"]))
    transition = dict(id=state["id"], final_state_id=state["id"],
                      initial_state_id=None if row["fluorescence"] else "gs",
                      process="fluorescence" if row["fluorescence"] else "vertical_excitation",
                      geometry_id=state["geometry_id"], orbital_character=transition_character(row["type"]),
                      references=[], results=[], properties=[])
    if row["fluorescence"]:
        transition.update(initial_state_id=state["id"], final_state_id="gs")
    for key, basis in [("energy", "aug-cc-pVTZ"), ("referenceQZ", "aug-cc-pVQZ")]:
        if row[key] is None:
            continue
        construction = (fields.get("Method") or fields.get("Method (all in RO)")) if key == "energy" else fields.get("Corr. Method")
        transition["references"].append(measurement(
            "energy", row[key], "eV", dict(source, field="TBE/AVTZ" if key == "energy" else "TBE/AVQZ"),
            "TBE", basis, construction=construction,
            **({"safe": {"Y": True, "N": False}.get(row["safe"])} if key == "energy" else {})
        ))
    for key, val in fields.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        prop = re.fullmatch(r"(f|%T1)\s*\[([^]]+)\]", key)
        if prop:
            method, basis = split_level(prop[2], "aug-cc-pVTZ")
            owner = transition if prop[1] == "f" else state
            owner["properties"].append(measurement(
                "oscillator_strength" if prop[1] == "f" else "single_excitation_percent", val,
                "1" if prop[1] == "f" else "%", dict(source, field=key), method, basis))
        elif not re.match(r"^(?:Size|Group|Spin|TBE(?:/|$)|%|f\s*\[)", key, re.I):
            method, basis = split_level(key, row.get("methodBases", {}).get(key, "aug-cc-pVTZ"))
            transition["results"].append(measurement("energy", val, "eV", dict(source, field=key), method, basis))
    return state, transition


def write_structured(root, assets, collections, molecules, revision, detailed=None):
    """Build an archive and a property index from the same rows as the website."""
    target = assets / "v2"
    target.mkdir(exist_ok=True)
    records = {}
    properties = {}
    factors = {}

    def file_for(collection, molecule):
        key = (collection, molecule)
        return records.setdefault(key, {
            "schema_version": 2, "schema_revision": 1, "collection": collection, "molecule_id": molecule,
            "reference_charge": molecules[molecule]["charge"],
            "name": molecules[molecule]["name"], "formula": molecules[molecule]["formula"],
            "states": {}, "transitions": {},
        })

    for collection, rows in collections.items():
        for row in rows:
            sid, path = row["stateId"], row["source"]
            record = file_for(collection, row["moleculeId"])
            if "fields" in row:
                source = dict(path=path, state_id=sid)
                state, transition = neutral_state(row, source, record["reference_charge"])
                record["states"][sid] = state
                record["transitions"][sid] = transition
                if detailed and sid in detailed:
                    for m in detailed[sid]:
                        if m["observable"] == "energy":
                            owner = transition["references"] if m["method"] == "TBE" else transition["results"]
                            owner.append(m)
                        elif m["observable"] == "oscillator_strength":
                            transition["properties"].append(m)
                        else:
                            state["properties"].append(m)
                continue

            geometry = dict(geometry_id=row["geometryId"], benchmark_xyz=row["benchmarkXyz"])
            source = dict(path=path, sector=row["state"], root=row["root"])
            state = record["states"].setdefault(sid, dict(id=sid, label=row["state"], source=source, charge=record["reference_charge"] + (2 if collection == "DIPs" else 1),
                spatial_symmetry=None, symmetry_root=None, multiplicity=None, properties=[], **geometry))
            if collection == "valence_IPs" and row.get("stateDescription"):
                description = row["stateDescription"]
                state.update(label=description["electronic_state_label"], multiplicity=description["multiplicity"],
                             symmetry=description["symmetry"], symmetry_root=description["symmetry_root"],
                             configuration=description["configuration"], assignment_source=description["source"],
                             source_label_review_notes=description["source_label_review_notes"])
                state["source"] = dict(source, label=description["electronic_state_label"])
                state.update(state_notation(description["electronic_state_label"], description["multiplicity"]))
            if collection == "core_IPs":
                state["ionization"] = core_targets(root)[Path(path).stem]
                state["label"] = state["ionization"]["orbital_label"] + " core ionization"
            elif collection == "DIPs":
                state["multiplicity"] = {"singlet": 1, "triplet": 3}[row["state"]]
            transition = record["transitions"].setdefault(sid, dict(
                id=sid, initial_state_id="gs", final_state_id=sid,
                process={"DIPs": "double_ionization", "core_IPs": "core_ionization",
                         "valence_IPs": "satellite_ionization" if row["state"] == "Satellite" else "valence_ionization"}[collection],
                **geometry, references=[], results=[], properties=[],
            ))
            extra = {}
            if row["weight"] is not None:
                extra["quasiparticle_weight"] = row["weight"]
            if row["uncertainty"] is not None:
                extra["uncertainty"] = row["uncertainty"]
            if collection == "core_IPs":
                flow = {"evGF2@HF": 1, "qsGF2": 1, "evGW@HF": 500, "qsGW": 500}.get(row["method"])
                if flow is not None:
                    extra["settings"] = {"srg_flow_parameter": flow}
                if row["method"] == "G0W0@PBEh":
                    extra["settings"] = dict(exact_exchange_fraction=.70 if state["ionization"]["element"] in {"Si", "P", "S", "Cl"} else .45,
                                             eta_hartree=0, quasiparticle_equation="nonlinear")
                if row["method"] == "sCI":
                    extra["approximation"] = "CVS"
            if collection == "DIPs" and row["method"] == "TDA dynBSE@GW":
                if path not in factors:
                    factors[path] = json.loads((root / path).read_text())["methods"][row["method"]]
                block = factors[path]
                extra["settings"] = block["settings"]
                extra["dynamic_correction_factor"] = block["dynamic_correction_factors"]["aug-cc-pvtz"][row["state"]][row["root"] - 1]
                source = dict(source, **block["source"])
            owner = transition["references"] if row["method"] == "sCI" else transition["results"]
            owner.append(measurement("energy", row["energy"], "eV", source, row["method"], row["basis"], **extra))

    counts = defaultdict(int)
    files = []
    summary = defaultdict(int)
    with ZipFile(target / "QUESTDB-v2.zip", "w", ZIP_DEFLATED) as archive:
        for (collection, molecule), record in sorted(records.items()):
            record["states"] = [{"id": "gs", "label": "Ground state", "charge": record["reference_charge"],
                "multiplicity": None, "spatial_symmetry": None, "symmetry_root": None, "properties": []}, *record["states"].values()]
            record["transitions"] = list(record["transitions"].values())
            state_ids = {state["id"] for state in record["states"]}
            if len(state_ids) != len(record["states"]):
                raise ValueError(f"Duplicate state IDs in {collection}/{molecule}")
            for transition in record["transitions"]:
                if any(transition[key] not in state_ids for key in ("initial_state_id", "final_state_id")):
                    raise ValueError(f"Unassigned state in {collection}/{molecule}")
                for item in transition["references"] + transition["results"]:
                    if not item["method"] or (not item["basis"] and item.get("basis_status") != "unresolved") or item["unit"] != "eV":
                        raise ValueError(f"Incomplete energy metadata in {collection}/{molecule}: {item}")
            validate_molecule(record)
            counts[collection] += len(record["transitions"])
            props = {s["id"]: s.get("properties", []) for s in record["states"]}
            for t in record["transitions"]:
                items = props[t["id"]] + t["properties"]
                if items:
                    properties[t["id"]] = items
                    for item in items:
                        summary[item["observable"]] += 1
            path = f"{collection}/{molecule}.json"
            archive.writestr(path, json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2))
            files.append(path)
        index = dict(schema_version=2, revision=revision, transitions=dict(counts), files=files,
                     property_counts=dict(summary))
        archive.writestr("manifest.json", json.dumps(index, indent=2))
    expected = {group: len({r["stateId"] for r in rows}) for group, rows in collections.items()}
    if expected != counts:
        raise ValueError(f"Structured export changed transition coverage: {counts} versus {expected}")
    index["property_files"] = []
    for group, rows in collections.items():
        data = {r["stateId"]: properties[r["stateId"]] for r in rows if r["stateId"] in properties}
        if data:
            index["property_files"].append(group)
            (target / f"{group}-properties.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    (target / "manifest.json").write_text(json.dumps(index, indent=2))
    return index
