"""Normalize species, annotate transitions, and package benchmark inputs."""

from collections import Counter, defaultdict
import csv
import json
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PAPERS = {
    "MAIN": "10.1021/acs.jctc.5c00975",
    "RAD": "10.1021/acs.jctc.5c00975",
    "BIO": "10.1021/acs.jctc.5c00975",
    "CHROM": "10.1021/acs.jctc.4c00906",
    "TM": "10.1021/acs.jctc.3c01080",
    "valence_IPs": "10.1021/acs.jctc.4c00216",
    "core_IPs": "10.1021/acs.jctc.6c00713",
    "DIPs": "10.1063/5.0250155",
}
NAMES = {
    "indigo_model": "Indigo (Model)", "thioindigo_model": "Thioindigo (Model)",
    "selenoindigo_model": "Selenoindigo (Model)",
    "Ar": "Argon", "BeO": "Beryllium monoxide", "BF": "Boron monofluoride",
    "BH": "Boron monohydride", "BH2": "Boron dihydride radical", "BH3": "Borane", "BN": "Boron mononitride",
    "CH2CHF": "Vinyl fluoride", "CH3CN": "Acetonitrile", "CH3F": "Fluoromethane",
    "CH3NC": "Methyl isocyanide", "CH3OH": "Methanol", "CH4": "Methane",
    "Cl2": "Chlorine", "CS": "Carbon monosulfide", "F2": "Fluorine",
    "HCN": "Hydrogen cyanide", "HCOOH": "Formic acid", "HF": "Hydrogen fluoride",
    "HNCO": "Isocyanic acid", "HOF": "Hypofluorous acid", "LiCl": "Lithium chloride",
    "LiF": "Lithium fluoride", "Ne": "Neon", "NH2F": "Fluoramine",
    "OCS": "Carbonyl sulfide", "P2": "Diphosphorus", "PH3": "Phosphine",
    "PN": "Phosphorus mononitride", "SiH4": "Silane", "SiO": "Silicon monoxide",
    "NO": "Nitric oxide", "NO2": "Nitrogen dioxide", "OH": "Hydroxyl",
    "NH2": "Amino radical", "CH3": "Methyl radical", "HCO": "Formyl radical",
    "CN": "Cyano radical", "ClO2": "Chlorine dioxide",
}
DISPLAY_FORMULAS = {
    "hydrogen_chloride": "HCl", "HF": "HF", "LiCl": "LiCl", "LiF": "LiF",
    "SiH4": "SiH4", "PH3": "PH3", "SiO": "SiO", "CuCl": "CuCl",
}
EXCLUDED_LABELS = {"BH_ES": {"BH2"}}
FLUORESCENCE_GEOMETRIES = {"^1A_u[F]": "acetylene_ES1", "^1A_2[F]": "acetylene_ES2"}
TYPO_FIX = "20ada882a5d45c312a329a6b9a63fbc677630de1"
# The previous and corrected values and the repeated-symmetry occurrence
# identify these documented corrections without relying on a file line number.
REFERENCE_REVISIONS = {
    ("Borole.json", "^1B_1", 1): ((4.000, 4.863), None),
    ("HCO.json", "^2A'", 2): ((6.153, 6.149), (6.164, 6.160)),
    ("HCO.json", "^2A'", 3): ((6.365, 6.361), (6.375, 6.368)),
    ("HCO.json", "^4A''", 1): ((6.392, 6.374), (6.407, 6.389)),
    ("Nitromethyl.json", "^2B_2", 3): ((6.632, 6.509), None),
}


def molecular_formula(path, species, charge=None):
    lines = path.read_text().splitlines()
    count = int(lines[0])
    elements = Counter(line.split()[0] for line in lines[2:2 + count])
    order = sorted(elements, key=lambda atom: ({"C": 0, "H": 1}.get(atom, 2), atom)
                   if "C" in elements else (0, atom))
    charge = (1 if species.endswith("+") else 0) if charge is None else charge
    suffix = ((str(abs(charge)) if abs(charge) != 1 else "") + ("+" if charge > 0 else "-")) if charge else ""
    return "".join(atom + (str(elements[atom]) if elements[atom] > 1 else "") for atom in order) + suffix


STATE_ID_ALIASES = json.loads((Path(__file__).resolve().parents[1] / "data/state-id-aliases.json").read_text())


def state_id(*parts):
    identifier = sha256(repr(parts).encode("utf-8")).hexdigest()[:20]
    return STATE_ID_ALIASES.get(identifier, identifier)


def annotate(root, collections, geometries, registry):
    geometry_by_id = {g["id"]: g for g in geometries}
    by_label = defaultdict(list)
    species_index = {}
    pending = registry.get("pendingSpecies", {})
    for species, entry in pending.items():
        if any(g["species"] == species for g in geometries):
            raise ValueError(f"{species}: remove pending status once a geometry is registered")
        species_index[species] = {
            "id": species, "name": entry["name"], "formula": entry["formula"],
            "aliases": {entry["formula"], *entry["labels"]}, "collections": set(),
            "geometries": [], "geometryNote": entry["note"], "charge": entry.get("charge", 0),
        }
    for geometry in geometries:
        entry = registry["geometries"][geometry["id"]]
        species = entry["species"]
        # Keep the registry's species IDs so formula isomers never get merged.
        charge = entry.get("charge", 1 if species.endswith("+") else 0)
        formula = molecular_formula(root / geometry["source"], species, charge)
        molecule = species_index.setdefault(species, {
            "id": species, "name": NAMES.get(species, species[0].upper() + species[1:].replace("_", " ")),
            "formula": DISPLAY_FORMULAS.get(species, formula), "charge": charge,
            "aliases": {formula}, "collections": set(), "geometries": [],
        })
        if molecule["charge"] != charge:
            raise ValueError(f"Inconsistent geometry charge for {species}")
        geometry["variant"] = entry.get("variant")
        geometry["moleculeId"] = species
        molecule["geometries"].append(geometry["id"])
        if entry.get("default") or "defaultGeometry" not in molecule:
            molecule["defaultGeometry"] = geometry["id"]
        molecule["aliases"].update([geometry["id"], *geometry["aliases"], *(label.strip() for label in geometry["labels"])])
        for group in geometry["subsets"]:
            for label in geometry["labels"]:
                by_label[group, label].append(geometry)

    for group, rows in collections.items():
        for row in rows:
            if "fields" in row:
                candidates = by_label[group, row["molecule"]]
                # An exact XYZ stem outranks a normalized collision (BH2/BH_2).
                exact = [g for g in candidates if Path(g["source"]).stem.casefold() == row["molecule"].strip().casefold()]
                candidate_species = {g["moleculeId"] for g in exact or candidates}
                if not candidate_species:
                    candidate_species = {key for key, entry in pending.items()
                                         if group in entry["collections"] and row["molecule"].strip() in entry["labels"]}
                if len(candidate_species) != 1:
                    raise ValueError(f"{row['source']}: ambiguous or missing species for {row['molecule']!r}")
                species = candidate_species.pop()
                variants = [g for g in candidates if g["moleculeId"] == species]
                if row["fluorescence"]:
                    variants = [g for g in variants if (g["variant"] or "").startswith("ES")]
                    if species == "acetylene":
                        gid = FLUORESCENCE_GEOMETRIES.get(re.sub(r"\s+", "", row["state"]))
                        variants = [g for g in variants if g["id"] == gid]
                else:
                    variants = [g for g in variants if not (g["variant"] or "").startswith("ES")]
                if len(variants) == 1:
                    row["geometryId"] = variants[0]["id"]
                for revised, pair in zip(("energy", "referenceQZ"), REFERENCE_REVISIONS.get(
                    (Path(row["source"]).name, row["state"].strip(), row["occurrence"]), ()
                )):
                    if pair and row[revised] == pair[1]:
                        row.setdefault("revisions", []).append({
                            "field": revised, "previous": pair[0], "value": pair[1],
                            "commit": TYPO_FIX, "reason": "Corrected a transcription error.",
                        })
            else:
                species = geometry_by_id[row["geometryId"]]["moleculeId"]
            molecule = species_index[species]
            row.update(collection=group, moleculeId=species, name=molecule["name"],
                       formula=molecule["formula"],
                       paper=None if row.get("fields", {}).get("Reference") == "Unpublished" else PAPERS[group])
            if molecule.get("geometryNote"):
                row["geometryNote"] = molecule["geometryNote"]
            molecule["collections"].add(group)
            molecule["aliases"].add(row["molecule"].strip())

    for molecule in species_index.values():
        for field in ("aliases", "collections"):
            molecule[field] = sorted(molecule[field])
        for gid in molecule["geometries"]:
            geometry_by_id[gid].update(displayName=molecule["name"], formula=molecule["formula"],
                                       default=gid == molecule["defaultGeometry"],
                                       aliases=sorted(set(geometry_by_id[gid]["aliases"]) | set(molecule["aliases"])))
    return species_index


def write_pack(out, slug, title, rows, geometries, repository, revision):
    filename = f"downloads/QUESTDB-{slug}-{revision[:12]}.zip"
    if not rows:
        raise ValueError(f"No reference states for benchmark pack {slug}")
    charged = "basis" in rows[0]
    pending = [row for row in rows if not row.get("geometryId")]
    rows = [row for row in rows if row.get("geometryId")]
    if not rows:
        raise ValueError(f"No geometries available for benchmark pack {slug}")
    reference_basis = rows[0]["basis"] if charged else "aug-cc-pVTZ"
    reference = f"{'sCI' if charged else 'TBE'} / {reference_basis}"
    reference_rows = [["state_id", "molecule", "formula", "state", "site", "root",
                       "geometry", "reference", "reference_eV", "source_json", "collection_reference",
                       "uncertainty_eV", "safe", "spin_multiplicity", "character", "transition_type",
                       "source_flags", "reference_method", "TBE_aug_cc_pVQZ_eV", "basis_correction_method"]]
    files = {}
    for row in rows:
        if row["energy"] is None:
            raise ValueError(f"Missing reference energy for {row['stateId']} in {slug}")
        fields = row.get("fields", {})
        geometry = geometries[row["geometryId"]]
        source = row.get("benchmarkXyz", geometry["source"])
        name = geometry["id"] if source == geometry["source"] else Path(source).stem + "-benchmark"
        xyz = f"geometries/{name}.xyz"
        payload = (out / "xyz" / source).read_bytes()
        if files.setdefault(xyz, payload) != payload:
            raise ValueError(f"Conflicting benchmark geometries for {xyz}")
        reference_rows.append([
            row["stateId"], row["name"], row["formula"], row["state"].strip(), row.get("site", ""),
            row.get("root", row.get("occurrence")), xyz,
            reference, row["energy"], f"{repository}/blob/{revision}/{row['source']}",
            f"https://doi.org/{row['paper']}" if row.get("paper") else "Unpublished",
            row.get("uncertainty"), row.get("safe"), row.get("spin"), row.get("character"), row.get("type"),
            fields.get("Special ?"), "sCI" if charged else fields.get("Method", fields.get("Method (all in RO)")),
            row.get("referenceQZ"), fields.get("Corr. Method"),
        ])

    def csv_bytes(records):
        buffer = StringIO(newline="")
        csv.writer(buffer).writerows(records)
        return buffer.getvalue().encode("utf-8")

    geometry_count = len(files)
    files["reference.csv"] = csv_bytes(reference_rows)
    if pending:
        files["geometry-pending.csv"] = csv_bytes([
            ["state_id", "molecule", "formula", "state", "reference_eV", "source_json", "geometry_status"],
            *([row["stateId"], row["name"], row["formula"], row["state"].strip(), row["energy"],
               f"{repository}/blob/{revision}/{row['source']}", row["geometryNote"]] for row in pending),
        ])
    files["results-template.csv"] = csv_bytes([
        ["state_id", "method", "basis", "calculated_eV"],
        *([r[0], "", "", ""] for r in reference_rows[1:]),
    ])
    files["README.txt"] = (
        f"QUESTDB · {title}\n\nSource commit: {revision}\n"
        f"{repository}/commit/{revision}\n"
        f"{len(rows)} states · {geometry_count} geometries · {reference}\n\n"
        "reference.csv defines the benchmark cases, energies in eV, geometry paths and citations.\n"
        + (f"{len(pending)} additional states await corrected geometries. Their references are in geometry-pending.csv; "
           "they are available in the website benchmark but are excluded from the ready-to-run template.\n" if pending else "")
        + "Empty metadata fields mean the source does not report a value.\n"
        + ("Charged root indices are one-based positions in the source arrays, grouped by state/sector.\n"
           if charged else
           "Neutral root numbers count repeated symmetry labels for a molecule in source order.\n"
           "The safe and source_flags fields preserve the source annotations. FL denotes fluorescence.\n"
           "If supplied, the aug-cc-pVQZ TBE is a separate reference value.\n")
        + "\n"
        "Keep the state IDs when filling results-template.csv. For more than one method,\n"
        "use one row per state and method/basis combination.\n"
        "The XYZ files are in angstrom. Use the exact XYZ assigned to each reference.\n"
        "Data and geometries are distributed under CC BY-SA 4.0 (see LICENSE).\n"
    ).encode("utf-8")
    files["LICENSE"] = (out / "LICENSE").read_bytes()
    with ZipFile(out / filename, "w") as archive:
        for name, payload in sorted(files.items()):
            archive.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED)
    return {
        "name": title, "file": filename, "count": len(rows), "geometries": geometry_count,
        "reference": reference, "kind": "charged" if charged else "neutral",
        **({"pendingGeometries": len(pending)} if pending else {}),
    }


def benchmark_packs(root, out, rows, geometries, read_json, repository, revision):
    selection = read_json(root / "website/benchmark-cases.json")
    neutral = {r["stateId"]: r for r in rows["MAIN"]}
    core = {r["stateId"]: r for r in rows["core_IPs"]
            if r["method"] == "sCI" and r["basis"] == "aug-cc-pCVTZ"}
    by_id = {g["id"]: g for g in geometries}
    packs = [
        ("diet-50", "Diet-50 · Main subset", [neutral[key] for key in selection["diet-50"]]),
        *[(group.lower(), title, [row for row in rows[group] if row["energy"] is not None])
          for group, title in [
              ("MAIN", "Main set"), ("RAD", "Radicals"), ("CHROM", "Chromophores"),
              ("BIO", "Biomolecules"), ("TM", "Transition metals"),
          ]],
        *[(slug, title, [row for row in rows["valence_IPs"]
                          if row["state"] == sector and row["method"] == "sCI" and row["basis"] == "aug-cc-pVTZ"])
          for slug, title, sector in [
              ("valence-ip-vtz", "Valence ionizations", "IP"),
              ("valence-satellites-vtz", "Valence satellites", "Satellite"),
          ]],
        ("core-ip-cvtz", "Core ionizations", [core[key] for key in selection["core-ip-cvtz"]]),
        ("double-ip-vtz", "Double ionizations", [row for row in rows["DIPs"]
          if row["method"] == "sCI" and row["basis"] == "aug-cc-pVTZ"]),
    ]
    return [write_pack(out, slug, title, entries, by_id, repository, revision)
            for slug, title, entries in packs]
