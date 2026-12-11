"""Validate the reviewed pp-BSE values and ADC(2.5) from molecular JSON."""

import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "website"))
from molecular_data import NEUTRAL_COLLECTIONS, collection_path, curated, state_transitions, normalized_molecule

STEP = Decimal("0.001")


def load(path):
    return normalized_molecule(json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal))


def main():
    adc_count = 0
    dip_results = {}
    for group in (*NEUTRAL_COLLECTIONS, "DIPs"):
        for path in sorted((ROOT / collection_path(group)).glob("*.json")):
            for state, transition in state_transitions(load(path)):
                if group == "DIPs":
                    for item in transition["results"]:
                        if item["method"] == "TDA dynBSE@GW":
                            name = Path(state["source"]["path"]).stem
                            key = name, state["source"]["sector"], item["basis"]
                            if key in dip_results:
                                raise ValueError(f"Duplicate DIP correction target: {key}")
                            dip_results[key] = item
                    continue
                methods = {(item["method"], item["basis"]): item for item in curated(transition["results"])}
                for (method, basis), item in methods.items():
                    if method != "ADC(2.5)" or item["value"] is None:
                        continue
                    a = methods["ADC(2)", basis]["value"]
                    b = methods["ADC(3)", basis]["value"]
                    expected = ((Decimal(a) + Decimal(b)) / 2).quantize(STEP, rounding=ROUND_HALF_UP)
                    if item["value"] != expected or item["printed_value"] != f"{expected:.3f}":
                        raise ValueError(f"{path}: wrong ADC(2.5) value or precision at {transition['id']}")
                    adc_count += 1

    ledger = ROOT / "charged/DIPs/dynamic_ppbse_erratum_2026.csv"
    keys = set()
    with ledger.open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            key = record["molecule"], record["spin"], record["basis"]
            item = dip_results[key]
            if key in keys:
                raise ValueError(f"Duplicate erratum entry: {key}")
            keys.add(key)
            if item["value"] != Decimal(record["corrected_eV"]):
                raise ValueError(f"{key}: erratum energy disagreement")
            factor = item["dynamic_correction_factor"]
            if factor != Decimal(record["dynamic_factor"]) or not 0 < factor <= 1:
                raise ValueError(f"{key}: dynamic factor disagreement")
            if item["settings"]["eta_hartree"] != Decimal(record["eta_hartree"]):
                raise ValueError(f"{key}: wrong corrected calculation setting")
            if item["source"]["doi"] != record["source_doi"] or item["source"]["table"] != record["source_table"]:
                raise ValueError(f"{key}: missing correction provenance")
    if len(keys) != 46 or keys != set(dip_results) or adc_count < 1137:
        raise ValueError("Incomplete ADC(2.5) or pp-BSE correction coverage")

    sources = load(ROOT / "data/properties/sources.json")
    esa = next(x for x in sources["datasets"] if x["id"] == "excited_state_absorption")
    if esa["preferred_supplement_doi"] != "10.1021/acs.jctc.6c00505.s001":
        raise ValueError("ESA import must use the corrected supplement")
    print(f"Validated {adc_count} ADC(2.5) values, {len(keys)} corrected DIPs and ESA source selection.")


if __name__ == "__main__":
    main()
