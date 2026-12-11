"""Refresh historical QUEST diet membership without rerunning subset optimization.

The first refresh requires independently corroborated state matching. Future
refreshes use stable transition IDs. All values are read from maintained MAIN
molecular JSON. Use --check to verify the committed projections and statistics.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "website"))
from molecular_data import excitation_fields, molecular_paths, read_molecule, state_transitions
from workbooks import normalized, symmetry

FILES = ("filtered_main_set.json", "diet_subset_50.json")
DIET = ROOT / "data/diet"
LEDGER = ROOT / "data/audits/diet-membership-crosswalk.json"
STATS = DIET / "current-statistics.json"
METHODS = ("CIS(D)", "CC2", "EOM-MP2", "STEOM-CCSD", "CCSD", "CCSD(T)(a)*", "CCSDR(3)", "CCSDT-3",
           "CC3", "CCSDT", "SOS-ADC(2) [TM]", "SOS-CC2", "SCS-CC2", "SOS-ADC(2) [QC]", "ADC(2)", "ADC(3)", "ADC(2.5)")
TOL = 0.00051
KEY = "State ID"


def read(path):
    return json.loads(path.read_text())


def write(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def equal(a, b):
    if finite(a) and finite(b):
        return abs(a - b) < TOL
    return a == b


def identity(row):
    return (normalized(row["Molecule"]), symmetry(row["State"]), row["Spin"])


def catalog():
    by_id, by_term, molecule_ids = {}, defaultdict(list), {}
    for path in molecular_paths(ROOT, ("MAIN",)):
        doc = read_molecule(path)
        for state, transition in state_transitions(doc):
            sid = transition["id"]
            fields = excitation_fields(doc, state, transition)
            by_id[sid] = fields
            molecule_ids[sid] = doc["molecule_id"]
            by_term[identity(fields)].append(sid)
    return by_id, by_term, molecule_ids


def lookup(row, by_id, by_term):
    if KEY in row:
        sid = row[KEY]
        if sid not in by_id:
            raise ValueError(f"Unknown canonical membership: {sid}")
        return sid, "stable_transition_id", []
    options = by_term[identity(row)]
    same_tbe = [sid for sid in options if equal(row["TBE/AVTZ"], by_id[sid]["TBE/AVTZ"])]
    if len(same_tbe) == 1:
        return same_tbe[0], "unique_term_and_reference", []
    matches = []
    for sid in options:
        fields = by_id[sid]
        methods = [m for m in METHODS if finite(row.get(m)) and finite(fields.get(m)) and equal(row[m], fields[m])]
        if len(methods) >= 3 and row.get("Type") == fields.get("Type") and row.get("V/R") == fields.get("V/R"):
            matches.append((sid,methods))
    if len(matches) != 1:
        raise ValueError(f"Unresolved historical membership: {row['Molecule']} {row['State']} {row['TBE/AVTZ']}; {matches}")
    return matches[0][0], "term_character_and_corroborating_method_energies", matches[0][1]


def refresh(rows, by_id, by_term):
    output, assignments, changes = [], [], []
    for index,row in enumerate(rows):
        sid, rule, methods = lookup(row,by_id,by_term)
        fields = by_id[sid]
        current = {KEY: sid, **fields}
        output.append(current)
        assignment = dict(row=index+1,state_id=sid,molecule=row["Molecule"],state=row["State"],rule=rule)
        if methods:
            assignment["matching_methods"] = methods
        assignments.append(assignment)
        delta = {key:dict(previous=row.get(key),current=fields.get(key))
                 for key in sorted((set(row)|set(fields))-{KEY}) if not equal(row.get(key),fields.get(key))}
        if delta:
            changes.append(dict(row=index+1,state_id=sid,molecule=row["Molecule"],state=row["State"],changes=delta))
    if len({row[KEY] for row in output}) != len(output):
        raise ValueError("Historical membership has duplicate canonical transition IDs")
    return output, assignments, changes


def statistics(rows, molecule_ids):
    result = {}
    for method in METHODS:
        errors = [row[method]-row["TBE/AVTZ"] for row in rows if finite(row.get(method)) and finite(row.get("TBE/AVTZ"))]
        if errors:
            result[method] = dict(count=len(errors), MAE=math.fsum(abs(e) for e in errors)/len(errors),
                                  MSE=math.fsum(errors)/len(errors), RMSE=math.sqrt(math.fsum(e*e for e in errors)/len(errors)))
    return dict(rows=len(rows),canonical_molecules=len({molecule_ids[r[KEY]] for r in rows}),
                distinct_source_molecule_labels=len({normalized(r["Molecule"]) for r in rows}),
                safe=sum(r.get("Safe ? (~50 meV)")=="Y" for r in rows),
                methods=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    parser.add_argument("--historical-revision",help="Git revision of the initial historical diet files (first refresh only).")
    args=parser.parse_args()
    by_id,by_term,molecule_ids=catalog()
    existing_ledger=read(LEDGER) if LEDGER.exists() else None
    if not existing_ledger and (args.check or not args.historical_revision):
        raise ValueError("Initial refresh requires the original Git revision and --write")
    datasets, initial = {}, {}
    for file in FILES:
        path=DIET/file
        old=read(path)
        current, assignments, changes=refresh(old,by_id,by_term)
        if args.check and old!=current:
            raise ValueError(f"Stale diet dataset: {file}")
        if existing_ledger:
            expected=[entry["state_id"] for entry in existing_ledger["files"][file]["assignments"]]
            if [row[KEY] for row in current]!=expected:
                raise ValueError(f"Changed historical diet membership: {file}")
        else:
            initial[file]=dict(original_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              assignments=assignments,initial_changes=changes)
        datasets[file]=current
        print(file,len(current),"rows; changed reference values:",sum("TBE/AVTZ" in x["changes"] for x in changes),
              "rows with changes:",len(changes))
    if not {r[KEY] for r in datasets[FILES[1]]}<={r[KEY] for r in datasets[FILES[0]]}:
        raise ValueError("50-state diet is not a subset of the original 824-state membership")
    stats=dict(schema_version=1,reference="TBE/AVTZ",units="eV",scope="Fixed historical membership; current canonical values, no reoptimization",
               datasets={file:statistics(rows,molecule_ids) for file,rows in datasets.items()})
    if args.write:
        if not existing_ledger:
            write(LEDGER,dict(schema_version=1,historical_revision=args.historical_revision,files=initial))
        for file,rows in datasets.items():write(DIET/file,rows)
        write(STATS,stats)
    elif stats!=read(STATS):
        raise ValueError("Stale diet statistics")
if __name__=="__main__":main()
