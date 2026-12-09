"""Build a static QUESTDB explorer from the current Git checkout."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from structured import write_structured
from molecular_views import collection_views
from charged_metadata import core_targets

from catalog import EXCLUDED_LABELS, annotate, benchmark_packs, state_id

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
# This file has no method, molecule, or core-site identification.
CORE_SUPPLEMENT = "charged/core_IPs/output.json"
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


def load_geometry_registry():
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
    expected = {p.relative_to(ROOT).as_posix() for group in CHARGED
                for p in (ROOT / "charged" / group).glob("*.json")
                if p.relative_to(ROOT).as_posix() != CORE_SUPPLEMENT}
    benchmarks = registry["chargedBenchmarks"]
    if expected != set(benchmarks):
        raise ValueError(f"Geometry mappings missing: {sorted(expected - set(benchmarks))}; "
                         f"unexpected: {sorted(set(benchmarks) - expected)}")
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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def neutral_records(path):
    source = path.relative_to(ROOT).as_posix()
    occurrences = Counter()
    for row in read_json(path):
        if not isinstance(row, dict) or not row.get("Molecule") or not row.get("State"):
            raise ValueError(f"{source}: expected a molecule and state for every record")
        signature = (row["Molecule"].strip(), row["State"].strip())
        occurrences[signature] += 1
        occurrence = occurrences[signature]
        strength, strength_source = next((
            (value, key) for key, value in row.items() if key.startswith("f [") and number(value) and value >= 0
        ), (None, None))
        yield {
            "stateId": state_id(source, *signature, occurrence), "occurrence": occurrence,
            "strength": strength, "strengthSource": strength_source,
            "fluorescence": "FL" in str(row.get("Special ?", "")).split() or bool(re.search(r"\[F\]", row["State"])),
            "molecule": row["Molecule"], "state": row["State"], "source": source,
            "energy": row.get("TBE/AVTZ"), "referenceQZ": row.get("TBE/AVQZ"),
            "safe": row.get("Safe ? (~50 meV)"), "spin": row.get("Spin"),
            "character": row.get("V/R"), "type": row.get("Type"), "fields": row,
        }


def charged_records(path, group, mapping):
    source = path.relative_to(ROOT).as_posix()
    data = read_json(path)
    site = path.stem.partition("_")[2] if group == "core_IPs" else ""
    molecule = Path(mapping["benchmarkXyz"]).stem
    if group == "DIPs":
        methods = ((spin, method, {basis: values})
                   for method, block in data["methods"].items()
                   for basis, sectors in block["basis_sets"].items()
                   for spin, values in sectors.items())
    elif group == "valence_IPs":
        methods = ((sector, method, block)
                   for sector, entries in data.items()
                   for entry in entries for method, block in entry.items())
    else:
        methods = (("Core IP", method, block) for method, block in data.items())
    metadata = read_json(ROOT / "data/valence-state-metadata.json")["states"] if group == "valence_IPs" else {}
    for sector, method, block in methods:
        energies = block.get("Energy", block)
        for basis, values in energies.items():
            if values is None:
                continue
            basis_label = re.sub(r"^aug-cc-p(c?v[dtq56]z)$",
                                 lambda match: "aug-cc-p" + match[1].upper(), basis, flags=re.I)
            series = values if isinstance(values, list) else [values]
            weights = block.get("Z", {}).get(basis)
            uncertainties = block.get("Incertitudes", {}).get(basis)
            for offset, energy in enumerate(series):
                if energy is None:
                    continue
                if not number(energy):
                    raise ValueError(f"{source}: invalid energy for {method}/{basis}")
                weight = weights[offset] if isinstance(weights, list) and offset < len(weights) else (
                    weights if not isinstance(weights, list) and offset == 0 else None
                )
                uncertainty = uncertainties[offset] if isinstance(uncertainties, list) and offset < len(uncertainties) else (
                    uncertainties if not isinstance(uncertainties, list) and offset == 0 else None
                )
                identifier = state_id(source, sector, offset + 1)
                description = metadata.get(identifier)
                yield {
                    "stateId": identifier,
                    **({"electronicStateLabel": description["electronic_state_label"],
                        "spin": description["multiplicity"], "stateDescription": description} if description else {}),
                    "molecule": molecule, "state": sector, "source": source,
                    **({"site": site.capitalize()} if site else {}),
                    **mapping,
                    **({"coreTarget": core_targets(ROOT)[path.stem]} if group == "core_IPs" else {}),
                    "method": method, "basis": basis_label, "root": offset + 1,
                    "energy": energy, "weight": weight, "uncertainty": uncertainty,
                }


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
    collections = []
    neutral_molecules = {}
    collection_rows = {}
    registry, xyz_paths = load_geometry_registry()
    shutil.copyfile(ROOT / REGISTRY_PATH, assets / "geometry-registry.json")
    for group, label in (NEUTRAL | CHARGED).items():
        neutral = group in NEUTRAL
        directory = ROOT / ("data/json" if neutral else "charged") / group
        paths = sorted(directory.glob("*.json"))
        rows = [
            row for path in paths if path.relative_to(ROOT).as_posix() != CORE_SUPPLEMENT
            for row in (neutral_records(path) if neutral else charged_records(
                path, group, registry["chargedBenchmarks"][path.relative_to(ROOT).as_posix()]
            ))
        ]
        if not rows:
            raise ValueError(f"{group}: no data found")
        rows.sort(key=lambda row: row["molecule"].casefold())
        collection_rows[group] = rows
        if neutral:
            neutral_molecules[group] = {row["molecule"] for row in rows}
        collections.append({
            "id": group, "name": label, "kind": "neutral" if neutral else "charged",
            "rows": len(rows), "files": len({row["source"] for row in rows}),
        })
    geometries, downloads = geometry_assets(out, registry, xyz_paths, neutral_molecules)
    molecules = annotate(ROOT, collection_rows, geometries, registry)
    detailed = None
    if args.with_workbooks:
        from workbooks import import_workbooks
        detailed = import_workbooks(ROOT, assets, collection_rows, molecules)
    molecular_directory = ROOT / "data/molecular"
    if args.with_workbooks:
        structured = write_structured(ROOT, assets, collection_rows, molecules, revision, detailed)
    else:
        committed_index = read_json(molecular_directory / "manifest.json")
        structured = {key: committed_index[key] for key in
                      ("schema_version", "schema_revision", "files", "transitions", "property_counts")}
        structured["revision"] = revision
    if args.molecular_export_only:
        return
    projected_rows, molecular_transitions, property_files = collection_views(
        molecular_directory, assets, collection_rows, revision, archive_is_fresh=args.with_workbooks)
    from detailed import write_calculations
    structured.update(write_calculations(assets, molecular_transitions))
    structured["property_files"] = property_files
    structured["collection_index"] = "data/v2/collections"
    for property_file in (ROOT / "data/properties").glob("*.json"):
        shutil.copyfile(property_file, assets / "v2" / property_file.name)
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
    shutil.copyfile(ROOT / "data/valence-state-metadata.json", assets / "v2/valence-state-metadata.json")
    structured["workbooks"] = args.with_workbooks
    shutil.copyfile(ROOT / "data/schema/molecule-v2.schema.json", assets / "v2/molecule.schema.json")
    for group, rows in collection_rows.items():
        rows.sort(key=lambda row: row["name"].casefold())
        # Fetch the 100 shared state descriptions once, rather than repeat them
        # in every method/basis row of the flat charged table.
        exported_rows = [{key: value for key, value in row.items() if key != "stateDescription"} for row in rows] if group == "valence_IPs" else rows
        write_json(assets / f"{group}.json", exported_rows)
    write_json(assets / "molecules.json", molecules)
    write_json(assets / "geometries.json", geometries)
    packs = benchmark_packs(ROOT, out, projected_rows, geometries, read_json, REPO, revision)
    manifest = {
        "repository": REPO, "revision": revision, "date": date, "collections": collections,
        "geometries": len(geometries),
        "geometryDownloads": downloads, "benchmarkPacks": packs,
        "structured": structured,
        "neutralStates": sum(c["rows"] for c in collections if c["kind"] == "neutral"),
        "chargedStates": sum(len({row["stateId"] for row in collection_rows[c["id"]]})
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
