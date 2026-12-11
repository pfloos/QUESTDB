"""Build a static QUESTDB explorer from the current Git checkout."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from structured import write_structured
from molecular_v3 import publish_v3
from validation import validate_property_records
from molecular_views import collection_rows, write_collection_indexes
from multireference import integrate_copper, publish_multireference
from mr_crosswalk import integrate_reviewed
from molecular_data import ENERGY_DECIMALS, molecular_documents, state_transitions, read_json
from detailed import write_calculations

from catalog import EXCLUDED_LABELS, annotate, benchmark_packs

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/pfloos/QUESTDB"
NEUTRAL = {
    "MAIN": "Main set", "RAD": "Radicals", "CHROM": "Chromophores",
    "BIO": "Biomolecules", "TM": "Transition metals",
}
CHARGED = {
    "valence_IPs": "Valence ionizations",
    "core_IPs": "Core ionizations",
    "DIPs": "Double ionizations",
}
REGISTRY_PATH = "geometries/registry.json"
NEUTRAL_XYZ = "geometries/xyz"
BENCHMARK_XYZ = {
    "valence_IPs": "charged/valence_IPs/geometries",
    "core_IPs": "charged/core_IPs/geometries",
    "DIPs": "charged/valence_IPs/geometries",
}
BENCHMARK_GROUPS = {"valence_IPs": "Valence IP", "core_IPs": "Core IP", "DIPs": "DIP"}
# Source labels that differ from the XYZ filenames, including known variants.
GEOMETRY_ALIASES = {
    "Carbon dioxyde": "carbon_dioxide",
    "Criegee Interm.": "Criegee_intermediate",
    "Napthoquinone": "naphthoquinone",
    "Nitrodimethylaniline": "nitrodimethylaniniline",
    "Dimethylaminobenzonitrile": "dimethylaminobenzonitrile_1",
    "Dimethylaminobenzonitrile (twisted)": "dimethylaminobenzonitrile_2",
    "Indacene (C2h)": "indacene_1",
    "Indacene (D2h)": "indacene_2",
    "Pentalene": "pentalene_1",
    "Pentalene (D2h)": "pentalene_2",
    "Phenyl-pyrrole": "phenyl-pyrrole_1",
    "Phenyl-pyrrole (twisted)": "phenyl-pyrrole_2",
}


def geometry_key(label):
    return "".join(c for c in unicodedata.normalize("NFKC", label).lower() if c.isalnum())


def load_geometry_registry(records):
    registry = read_json(ROOT / REGISTRY_PATH)
    if registry["schemaVersion"] != 1 or registry["units"] != "angstrom":
        raise ValueError("Unsupported geometry registry schema or units")
    entries = registry["geometries"]
    paths = {p.relative_to(ROOT).as_posix() for directory in {NEUTRAL_XYZ, *BENCHMARK_XYZ.values()}
             for p in (ROOT / directory).glob("*.xyz")}
    canonical = {entry["xyz"]: key for key, entry in entries.items()}
    if (len(canonical) != len(entries) or len({key.casefold() for key in entries}) != len(entries)
            or any(not re.fullmatch(r"[A-Za-z0-9_+.-]+", key) for key in entries)):
        raise ValueError("Canonical geometry paths and IDs must be unique and valid")
    for key, entry in entries.items():
        if 'charge' in entry and (isinstance(entry['charge'], bool) or not isinstance(entry['charge'], int)):
            raise ValueError(f'{key}: geometry charge must be an integer')
        if entry['species'].endswith(('+', '-')) and 'charge' not in entry:
            raise ValueError(f'{key}: an ionic species needs an explicit registry charge')
    by_species = {}
    for entry in entries.values():
        by_species.setdefault(entry["species"], []).append(entry)
    for species, variants in by_species.items():
        if len(variants) > 1 and sum(entry.get("default") is True for entry in variants) != 1:
            raise ValueError(f"{species}: select exactly one default geometry")
    benchmarks = registry["chargedBenchmarks"]
    assigned = {}
    for record in records:
        if record["collection"] not in CHARGED:
            continue
        for state, transition in state_transitions(record):
            source = state["source"]["path"]
            mapping = {"geometryId": transition["geometry_id"], "benchmarkXyz": transition["benchmark_xyz"]}
            if assigned.setdefault(source, mapping) != mapping:
                raise ValueError(f"{source}: conflicting benchmark geometry assignments")
    if assigned != benchmarks:
        raise ValueError("Molecular and registry benchmark geometry assignments differ")
    mapped = dict(canonical)
    for source, mapping in benchmarks.items():
        group = source.split("/")[1]
        original = mapping["benchmarkXyz"]
        key = mapping["geometryId"]
        if key not in entries or Path(original).parent.as_posix() != BENCHMARK_XYZ[group]:
            raise ValueError(f"{source}: invalid geometry mapping")
        if mapped.setdefault(original, key) != key:
            raise ValueError(f"{original}: conflicting canonical geometry IDs")
    if set(mapped) != paths or any(source.startswith(NEUTRAL_XYZ + "/") and source not in canonical for source in paths):
        raise ValueError(f"Unregistered XYZ files: {sorted(paths - set(mapped))}; "
                         f"missing source XYZ files: {sorted(set(mapped) - paths)}")
    return registry, paths


def geometry_assets(out, registry, paths, neutral_molecules):
    for source in sorted(paths):
        destination = out / "xyz" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, destination)

    records = {}
    for key, entry in registry["geometries"].items():
        source = entry["xyz"]
        path = Path(source)
        filename = "xyz/" + path.with_name(f"{key}.xyz").as_posix()
        if filename != "xyz/" + source:
            if filename.removeprefix("xyz/") in paths:
                raise ValueError(f"{key}: canonical filename would overwrite a source XYZ")
            shutil.copyfile(ROOT / source, out / filename)
        groups, subsets, labels = [], [], set()
        if source.startswith(NEUTRAL_XYZ + "/"):
            groups.append("Neutral")
            stem, base = geometry_key(path.stem), geometry_key(entry["species"])
            for subset, molecules in neutral_molecules.items():
                matches = {
                    molecule for molecule in molecules
                    if molecule.strip() not in EXCLUDED_LABELS.get(key, ())
                    and (stem == geometry_key(GEOMETRY_ALIASES[molecule])
                        if molecule in GEOMETRY_ALIASES else geometry_key(molecule) in (stem, base))
                }
                if matches:
                    subsets.append(subset)
                    labels.update(matches)
        records[key] = {
            "id": key, "name": key, "species": entry["species"], "source": source, "file": filename,
            "groups": groups, "subsets": subsets, "labels": sorted(labels), "aliases": set(),
            **({"note": entry["note"]} if "note" in entry else {}),
        }
    for source, mapping in registry["chargedBenchmarks"].items():
        record = records[mapping["geometryId"]]
        group = BENCHMARK_GROUPS[source.split("/")[1]]
        if group not in record["groups"]:
            record["groups"].append(group)
        record["aliases"].add(Path(mapping["benchmarkXyz"]).stem)
        record["aliases"].add(Path(source).stem)
    for record in records.values():
        record["aliases"] = sorted(record["aliases"])
    geometries = list(records.values())

    groups = {"all": "All geometries", "Neutral": "All neutral sets",
              **{key: f"{key} · {label}" for key, label in NEUTRAL.items()},
              "Valence IP": "Valence IP", "Core IP": "Core IP", "DIP": "Double IP"}
    downloads = []
    (out / "downloads").mkdir(exist_ok=True)
    for group, label in groups.items():
        members = [record for record in geometries
                   if group == "all" or group in record["groups"] or group in record["subsets"]]
        if not members:
            continue
        filename = f"downloads/QUESTDB-geometries-{group.lower().replace(' ', '-')}.zip"
        with ZipFile(out / filename, "w") as archive:
            for record in members:
                entry = ZipInfo(record["file"].removeprefix("xyz/"))
                archive.writestr(entry, (out / record["file"]).read_bytes(), compress_type=ZIP_DEFLATED)
        downloads.append({"id": group, "name": label, "count": len(members), "file": filename})
    return geometries, downloads


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "site")
    parser.add_argument("--with-workbooks", action="store_true", help="Import detailed workbook measurements (requires openpyxl)")
    parser.add_argument("--molecular-export-only", action="store_true",
                        help="Rebuild the molecular archive and reports from repository sources")
    args = parser.parse_args()
    if args.molecular_export_only:
        args.with_workbooks = True
    out = args.out.resolve()
    assets = out / "data"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("style.css", "app.js", "views.js", "spectrum.js", "benchmark.js", "properties.js", "quest-mark.svg"):
        shutil.copyfile(ROOT / "website" / name, out / name)
    shutil.copyfile(ROOT / "logo/TOC.jpg", out / "quest-art.jpg")
    shutil.copyfile(ROOT / "logo/ERC.png", out / "erc.png")
    shutil.copyfile(ROOT / "logo/ANR.jpg", out / "anr.jpg")
    shutil.copyfile(ROOT / "logo/IUF.png", out / "iuf.png")
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    revision, date = subprocess.check_output(
        ["git", "show", "-s", "--format=%H%n%cI", "HEAD"], cwd=ROOT, text=True
    ).splitlines()
    records = list(molecular_documents(ROOT))
    integrate_copper(ROOT, records)
    integrate_reviewed(ROOT, records)
    rows = collection_rows(records)
    collections = [{"id": group, "name": label, "kind": "neutral" if group in NEUTRAL else "charged",
                    "rows": len(rows[group]), "files": len({row["source"] for row in rows[group]})}
                   for group, label in (NEUTRAL | CHARGED).items()]
    neutral_molecules = {group: {row["molecule"] for row in rows[group]} for group in NEUTRAL}
    registry, xyz_paths = load_geometry_registry(records)
    shutil.copyfile(ROOT / REGISTRY_PATH, assets / "geometry-registry.json")
    geometries, downloads = geometry_assets(out, registry, xyz_paths, neutral_molecules)
    molecules = annotate(ROOT, rows, geometries, registry)
    detailed = None
    if args.with_workbooks:
        from workbooks import import_workbooks
        detailed = import_workbooks(ROOT, assets, rows, molecules)
    valence_annotations = (read_json(ROOT / "data/valence-state-metadata.json")["states"]
                           if args.with_workbooks else None)
    retired_sources = read_json(ROOT / "data/audits/retired-json-sources.json")
    structured = write_structured(assets, records, revision, retired_sources, detailed, valence_annotations)
    validate_property_records(ROOT, records)
    # The v2 ZIP is a private intermediate for exact scientific round-trip checks.
    # The maintained source and published molecular archive are exclusively v3.
    v3_index = publish_v3(assets, ROOT / "data/schema/molecule-v3.schema.json", registry["geometries"])
    (assets / "v2/QUESTDB-v2.zip").unlink()
    (assets / "v2/manifest.json").unlink()
    (assets / "v2/molecule.schema.json").unlink(missing_ok=True)
    structured = {**v3_index, "property_files": structured["property_files"]}
    if args.molecular_export_only:
        return
    neutral_transitions = {group: [] for group in NEUTRAL}
    for record in records:
        if record["collection"] in NEUTRAL:
            neutral_transitions[record["collection"]].extend(record["transitions"])
    structured.update(write_calculations(assets, neutral_transitions))
    structured["collection_index"] = "data/v2/collections"
    if valence_annotations is not None:
        rows = collection_rows(records)
        annotate(ROOT, rows, geometries, registry)
    write_collection_indexes(assets, rows)
    from property_publication import publish_property_datasets
    publish_property_datasets(ROOT, assets / "v2")
    publish_multireference(ROOT, assets / "v2")
    with (assets / "v2/naim-two-photon-comparison-audit.json").open("w", encoding="utf-8") as audit:
        subprocess.run([sys.executable, "-P", str(ROOT / "scripts/audit_two_photon_comparisons.py")],
                       stdout=audit, check=True, encoding="utf-8")
    from geometry_matching import BOHR_TO_ANGSTROM
    geometry_directory = assets / "v2/property-geometries"
    geometry_directory.mkdir(exist_ok=True)
    for source_name, archive_name in [("esa", "ESA"), ("fci", "FCI"), ("properties-2021", "Properties-2021")]:
        property_geometries = read_json(ROOT / f"data/properties/{source_name}-geometries.json")
        with ZipFile(out / f"downloads/QUESTDB-{archive_name}-geometries.zip", "w", ZIP_DEFLATED) as archive:
            for geometry in property_geometries["geometries"]:
                factor = BOHR_TO_ANGSTROM if geometry["coordinate_unit"] == "bohr" else 1
                source = geometry.get("source_section", "SI .s001")
                lines = [str(len(geometry["atoms"])),
                         f"{geometry['molecule']} {geometry['label']}, angstrom, {geometry['optimization_level']}, {archive_name} {source}"]
                lines.extend(atom["element"] + " " + " ".join(f"{coordinate * factor:.10f}" for coordinate in atom["coordinates"])
                             for atom in geometry["atoms"])
                text = "\n".join(lines) + "\n"
                filename = geometry["id"] + ".xyz"
                (geometry_directory / filename).write_text(text)
                archive.writestr(filename, text)
            archive.writestr("source-geometries.json", json.dumps(property_geometries, ensure_ascii=False, indent=2))
    for source_name, archive_name in [("naim-2024-two-photon", "TPA"), ("chrayteh-2021-main", "Chrayteh-2021")]:
        property_geometries = read_json(ROOT / f"data/properties/{source_name}.json")["geometries"]
        with ZipFile(out / f"downloads/QUESTDB-{archive_name}-geometries.zip", "w", ZIP_DEFLATED) as archive:
            for geometry in property_geometries:
                factor = BOHR_TO_ANGSTROM if geometry["coordinate_unit"] == "bohr" else 1
                lines = [str(len(geometry["atoms"])), f"{geometry['molecule']} source geometry, angstrom, {archive_name}"]
                lines.extend(atom["element"] + " " + " ".join(f"{coordinate * factor:.10f}" for coordinate in atom["coordinates"])
                             for atom in geometry["atoms"])
                text = "\n".join(lines) + "\n"
                filename = geometry["id"] + ".xyz"
                (geometry_directory / filename).write_text(text)
                archive.writestr(filename, text)
            archive.writestr("source-geometries.json", json.dumps(property_geometries, ensure_ascii=False, indent=2))
    shutil.copyfile(ROOT / "data/valence-state-metadata.json", assets / "v2/valence-state-metadata.json")
    structured["workbooks"] = args.with_workbooks
    for group, group_rows in rows.items():
        compatibility = [
            {key: value for key, value in row.items()
             if key not in {"stateDescription", "displayStateLabel", "curatedCalculations", "originalSource", "settings"}}
            for row in group_rows
        ]
        write_json(assets / f"{group}.json", compatibility)
    write_json(assets / "molecules.json", molecules)
    write_json(assets / "geometries.json", geometries)
    packs = benchmark_packs(ROOT, out, rows, geometries, read_json, REPO, revision)
    manifest = {
        "repository": REPO, "revision": revision, "date": date, "collections": collections,
        "geometries": len(geometries),
        "geometryDownloads": downloads, "benchmarkPacks": packs,
        "structured": structured,
        "historicalSources": retired_sources["revision"], "energyDecimals": ENERGY_DECIMALS,
        "neutralStates": sum(c["rows"] for c in collections if c["kind"] == "neutral"),
        "chargedStates": sum(len({row["stateId"] for row in rows[c["id"]]})
                             for c in collections if c["kind"] == "charged"),
    }
    write_json(assets / "manifest.json", manifest)
    template = (ROOT / "website/index.html").read_text(encoding="utf-8")
    embedded = json.dumps(manifest, ensure_ascii=False).replace("<", "\\u003c")
    index = template.replace("<!-- QUESTDB_MANIFEST -->", embedded).replace("QUESTDB_REVISION", revision)
    (out / "index.html").write_text(index, encoding="utf-8")
    print(f"Built {len(collections)} collections from {revision[:12]} in {out}")


if __name__ == "__main__":
    main()
