"""Validate reviewed pp-BSE values and normalized ADC(2.5) JSON precision."""
import csv
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEP = Decimal("0.001")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def main():
    adc_count = 0
    for path in sorted((ROOT / "data/json").glob("*/*.json")):
        text = path.read_text(encoding="utf-8")
        records = load(path)
        if not isinstance(records, list):
            continue
        for row in records:
            if "ADC(2.5)" not in row:
                continue
            value = row["ADC(2.5)"]
            if value is None:
                continue
            if not isinstance(value, Decimal) or value.as_tuple().exponent != -3:
                raise ValueError(f"{path}: ADC(2.5) must have three decimal places")
            a, b = row.get("ADC(2)"), row.get("ADC(3)")
            if not isinstance(a, (int, Decimal)) or not isinstance(b, (int, Decimal)):
                raise ValueError(f"{path}: missing ADC parents")
            expected = ((Decimal(a) + Decimal(b)) / 2).quantize(STEP, rounding=ROUND_HALF_UP)
            if value != expected:
                raise ValueError(f"{path}: ADC(2.5) {value} != {expected}")
            adc_count += 1
        literals = re.findall(r'"ADC\(2\.5\)"\s*:\s*([-+0-9.eE]+)', text)
        if any(not re.fullmatch(r"-?\d+\.\d{3}", value) for value in literals):
            raise ValueError(f"{path}: inconsistent ADC(2.5) number formatting")

    ledger = ROOT / "charged/DIPs/dynamic_ppbse_erratum_2026.csv"
    keys = set()
    with ledger.open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            molecule, spin = record["molecule"], record["spin"]
            key = (molecule, spin)
            if key in keys:
                raise ValueError(f"Duplicate erratum entry: {key}")
            keys.add(key)
            data = load(ROOT / "charged/DIPs" / f"{molecule}.json")
            block = data["methods"]["TDA dynBSE@GW"]
            basis = "aug-cc-pvtz"
            if block["basis_sets"][basis][spin] != [Decimal(record["corrected_eV"])]:
                raise ValueError(f"{molecule}/{spin}: erratum energy disagreement")
            factor = block["dynamic_correction_factors"][basis][spin][0]
            if factor != Decimal(record["dynamic_factor"]) or not 0 < factor <= 1:
                raise ValueError(f"{molecule}/{spin}: dynamic factor disagreement")
            if block["settings"]["eta_hartree"] != Decimal(record["eta_hartree"]):
                raise ValueError(f"{molecule}: wrong corrected calculation setting")
            if block["source"]["doi"] != record["source_doi"] or block["source"]["table"] != "I":
                raise ValueError(f"{molecule}: missing correction provenance")
    if len(keys) != 46 or {spin for _, spin in keys} != {"singlet", "triplet"}:
        raise ValueError("Incomplete 23-molecule / 46-transition correction ledger")

    sources = load(ROOT / "data/properties/sources.json")
    esa = next(x for x in sources["datasets"] if x["id"] == "excited_state_absorption")
    if esa["preferred_supplement_doi"] != "10.1021/acs.jctc.6c00505.s001":
        raise ValueError("ESA import must use the corrected supplement")
    print(f"Validated {adc_count} ADC(2.5) values, {len(keys)} corrected DIPs and ESA source selection.")


if __name__ == "__main__":
    main()
