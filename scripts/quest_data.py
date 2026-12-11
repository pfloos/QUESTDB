"""Read the molecular format and older tables exported by QUEST utilities."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "website"))
from molecular_data import (CHARGED_COLLECTIONS, CHARGED_DIRECTORY, NEUTRAL_COLLECTIONS,
                            NEUTRAL_PROCESSES, excitation_fields, molecular_paths, read_json, read_molecule,
                            state_transitions)


def input_files(path, *, neutral_only=True):
    """Expand a file, a collection directory, or a dataset directory."""
    path = Path(path)
    if path.is_file() and path.suffix == ".json":
        return [path]
    if not path.is_dir():
        raise ValueError(f"{path}: expected a JSON file or directory")
    manifest = path / "manifest.json"
    if manifest.is_file():
        index = read_json(manifest)
        if index.get("schema_version") in (2, 3):
            # The repository manifest indexes both dataset directories. The ZIP
            # retains its own collection-relative index.
            neutral = neutral_only or "collection_paths" in index
            return [path / name for name in index["files"]
                    if not neutral or name.split("/", 1)[0] in NEUTRAL_COLLECTIONS]
    if path.name == CHARGED_DIRECTORY.name:
        return [] if neutral_only else list(molecular_paths(path.parent, CHARGED_COLLECTIONS))
    return sorted(item for item in path.glob("*.json") if item.name != "manifest.json")


def excitation_rows(path):
    """Provide one wide row per neutral excitation for filters and statistics."""
    data = read_molecule(path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and data.get("schema_version") == 2 and "transitions" in data:
        return [excitation_fields(data, state, transition) for state, transition in state_transitions(data)
                if transition["process"] in NEUTRAL_PROCESSES]
    if isinstance(data, dict) and "Molecule" in data:
        return [data]
    raise ValueError(f"{path}: expected a molecular document or an excitation table")


def tabular_rows(path):
    """Flatten neutral documents and charged calculations for CSV/Parquet."""
    data = read_molecule(path)
    if isinstance(data, dict) and data.get("schema_version") == 2 and data.get("collection") not in NEUTRAL_COLLECTIONS:
        return [
            {
                "Molecule": data["name"], "Formula": data["formula"], "Collection": data["collection"],
                "State ID": transition["id"], "State": state["label"], "Process": transition["process"],
                "Geometry ID": transition["geometry_id"], "Role": role, "Method": item["method"],
                "Basis": item["basis"], "Energy (eV)": item["value"], "Uncertainty (eV)": item.get("uncertainty"),
                "Quasiparticle weight": item.get("quasiparticle_weight"),
                "Ionized element": state.get("ionization", {}).get("element"),
                "Ionized orbital": state.get("ionization", {}).get("atomic_shell"),
                "Source site": state.get("ionization", {}).get("source_site"),
                "HF orbital index": state.get("ionization", {}).get("hf_orbital_index"),
                "Ambiguous site assignment": state.get("ionization", {}).get("assignment_ambiguous"),
                "Settings": json.dumps(item.get("settings", {}), sort_keys=True),
                "Source": json.dumps(item.get("source", {}), ensure_ascii=False, sort_keys=True),
            }
            for state, transition in state_transitions(data)
            for role, measurements in (("reference", transition["references"]), ("calculation", transition["results"]))
            for item in measurements
        ]
    return excitation_rows(path)
