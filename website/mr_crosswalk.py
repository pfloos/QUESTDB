"""Source-backed multireference row assignments and non-destructive integration.

Terms and independent matched method energies are required. In particular,
an ordinal source row is never evidence for a QUESTDB electronic-state ID.
"""
from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from molecular_data import NEUTRAL_COLLECTIONS, state_transitions, workbook_measurement
from multireference import read_document, COPPER_STATES, ACTIVE_SIZE

RELATIVE_LEDGER = Path("data/audits/multireference-crosswalk.json")
TOL = 0.00051
ALIASES = {"c2": "carbon_dimer", "c3": "carbon_trimer", "criegee": "Criegee_intermediate",
           "c2h": "ethynyl"}


def norm(text):
    return re.sub(r"[^a-z0-9+\-]", "", unicodedata.normalize("NFKC", text).casefold())


def signature(text):
    term = text.split("(")[0].strip().replace("’", "'").replace("”", "''").replace("′", "'").replace("″", "''")
    term = term.replace('"', "''").replace("–", "-").replace("−", "-").replace(" ", "").replace("[F]", "")
    term = term.replace("Σ", "Sigma").replace("Π", "Pi").replace("Δ", "Delta").replace("Φ", "Phi").replace("Γ", "Gamma")
    m = re.fullmatch(r"(\d+)(Sigma|Pi|Delta|Phi|Gamma|[A-Z])([0-9]*)([gu]?)([+\-']*)([gu]?)", term)
    if not m:
        return None
    spin, sym, idx, par, sign, par2 = m.groups()
    return (int(spin[-1]), sym, int(idx) if idx else None, par or par2 or "", sign)


def canonical_signature(state):
    sym = state.get("spatial_symmetry")
    if not sym:
        return None
    return (state["multiplicity"], sym["symbol"], sym["index"], sym["inversion"] or "",
            sym["reflection"] or "'" * sym["primes"])


def method_name(column):
    method = column["method"]
    if column.get("ipea_enabled") is False:
        method += " (No IPEA)"
    return method


def canonical_method(method):
    return re.sub(r" IPEA$", "", method.replace(" NOIPEA", " (No IPEA)"))


def equivalent(value, source):
    """Distinguish exact millielectronvolt agreement from a rounded hundredth."""
    if abs(value - source) < TOL:
        return "exact"
    if abs(value * 100 - round(value * 100)) < 1e-7 and abs(value - source) <= 0.00500001:
        return "rounded_hundredth"
    return None


def row_evidence(row, table, transition):
    matches = {}
    existing = [item for item in transition["results"]
                if item["basis"] == table["basis"] and type(item["value"]) in (int, float)
                and not item.get("multireference_variant")]
    for column, cell in zip(table["columns"], row["energies"], strict=True):
        method = method_name(column)
        for source in cell:
            if "value" not in source:
                continue
            for item in existing:
                if canonical_method(item["method"]) != method:
                    continue
                quality = equivalent(item["value"], source["value"])
                if quality:
                    entry = dict(method=method, source_value=source["value"], canonical_value=item["value"], agreement=quality)
                    key = (method, source["value"])
                    if key not in matches or quality == "exact":
                        matches[key] = entry
    return sorted(matches.values(), key=lambda x: (x["method"], x["source_value"]))


def eligible(evidence):
    exact = {x["method"] for x in evidence if x["agreement"] == "exact"}
    methods = {x["method"] for x in evidence}
    return len(exact) >= 2 or len(methods) >= 3


def row_signature(name, table, row):
    term = signature(row["state"])
    # The C2 source uses Roman abbreviations for the linear terms.
    if name in {"c2", "beh", "ch", "oh"} and term:
        translated = tuple({"D": "Delta", "S": "Sigma", "P": "Pi"}.get(x, x) for x in term)
        if translated != term:
            return translated, "Roman linear-term abbreviation; canonical Greek term independently corroborated by the source energy pattern."
    if name == "nitrous_acid" and row["row"] == 3 and not row["state"]:
        previous = table["rows"][0]
        if (previous["state"] == "1A’(n,n-p*,p*)" and previous["active_space_text"] == ["(10,3)"]
                and row["active_space_text"] == ["(11,3)"] and "one Rydberg 3s orbital" in " ".join(table["notes"])):
            return signature(previous["state"]), "Blank continuation of the preceding state: alternate (18e,14o) active space versus (18e,13o); source notes and multiple existing energies corroborate the assignment."
    # These mappings are explicitly described in the table's own footnotes.
    if name == "benzoquinone":
        marker = row["state"][-1:]
        note = table["footnotes"].get(marker, "")
        alternate = re.search(r"Denoted (\d+[AB][0-9]?[gu]) in article using a different symmetry convention", note)
        if alternate:
            return signature(alternate[1]), note
    return term, None


def make_crosswalk(root, records):
    records = [r for r in records if r["collection"] in NEUTRAL_COLLECTIONS]
    by_id = defaultdict(list)
    for record in records:
        by_id[norm(record["molecule_id"])].append(record)
    entries, documents = [], {}
    for path in sorted((root / "data/cas/docx").glob("*_mrpt.docx")):
        name = path.stem.removesuffix("_mrpt")
        candidates = by_id[norm(ALIASES.get(name, name))]
        if name == "streptocyanine":
            candidates = [r for r in records if r["molecule_id"].startswith("streptocyanine-")]
        document = read_document(root, path)
        rel = document["source"]["path"]
        documents[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        for table_no, table in enumerate(document["tables"], 1):
            for row in table["rows"]:
                term, note = row_signature(name, table, row)
                options = []
                process = "fluorescence" if "[F]" in row["state"] else "vertical_excitation"
                for record in candidates:
                    for state, transition in state_transitions(record):
                        if transition["process"] != process or term is None or canonical_signature(state) != term:
                            continue
                        evidence = row_evidence(row, table, transition)
                        options.append(dict(state_id=transition["id"], label=state["label"],
                                            molecule=record["molecule_id"], collection=record["collection"],
                                            evidence=evidence, score=len({x["method"] for x in evidence})))
                good = [option for option in options if eligible(option["evidence"])]
                # Previously reviewed copper assignments are preserved and validated by integrate_copper.
                if name in ("cucl", "cuh"):
                    copper = next(k for k in COPPER_STATES if k.lower() == name)
                    assigned = COPPER_STATES[copper][row["row"]-2]
                    good = [option for option in options if option["state_id"] == assigned]
                    if len(good) != 1:
                        raise ValueError(f"Reviewed copper row changed: {rel} {table_no} {row['row']}")
                status = ("matched" if len(good) == 1 else "ambiguous" if len(good) > 1
                          else "no_signature" if term is None else "no_molecule" if not candidates
                          else "insufficient_evidence")
                entry = dict(path=rel, table=table_no, row=row["row"], label=row["state"], basis=table["basis"],
                             status=status, numeric_variants=sum("value" in v for cell in row["energies"] for v in cell))
                if note:
                    entry["term_source_note"] = note
                if len(good) == 1:
                    entry["assignment"] = good[0]
                else:
                    entry["candidates"] = sorted(options, key=lambda o: (-o["score"], o["state_id"]))
                entries.append(entry)
    collisions = defaultdict(list)
    for e in entries:
        if "assignment" in e:
            collisions[(e["path"], e["table"], e["assignment"]["state_id"])].append(e)
    for colliding in collisions.values():
        # The one documented alternate-active-space continuation is not a row collision.
        if (len(colliding) == 2 and colliding[0]["path"].endswith("/nitrous_acid_mrpt.docx")
                and {e["row"] for e in colliding} == {2,3} and colliding[1].get("term_source_note")):
            continue
        if len(colliding) > 1:
            for e in colliding:
                e["candidates"] = [e.pop("assignment")]
                e["status"] = "row_collision"
    rows = Counter(e["status"] for e in entries)
    variants = Counter()
    for e in entries:
        variants[e["status"]] += e["numeric_variants"]
    return dict(schema_version=1, matching_rule="Species, process, multiplicity, term and unique agreement: >=2 exact method levels or >=3 levels agreeing at historical hundredth precision. No row-order assignment except the already reviewed copper crosswalk.",
                document_sha256=documents, counts=dict(rows=dict(rows), variants=dict(variants)), rows=entries)


def source_locator(document, table_no, row, column_no, column, variant):
    return dict(**document["source"], table=table_no, row=row["row"], column=column_no,
                label=row["state"], method_header=column["header"], source_variant=variant)


def location(source):
    return (source.get("path"), source.get("table"), source.get("row"),
            source.get("column"), source.get("source_variant", 1))


def sources(item):
    yield item["source"]
    yield from item.get("additional_sources", [])
    if "multireference_source" in item:
        yield item["multireference_source"]


def source_settings(table, row, column, source):
    """Retain all reported settings. Never infer a variant's active space."""
    result = {"active_space_source_text": row["active_space_text"],
              "state_average_source_text": row["state_average_text"]}
    if row["active_space"]:
        result["active_space_candidates"] = row["active_space"]
    if row["state_average"]:
        result["state_average_candidates"] = row["state_average"]
    if "ipea_enabled" in column:
        result["ipea_enabled"] = column["ipea_enabled"]
        if not column["ipea_enabled"]:
            result["ipea_shift_hartree"] = 0.0
    if column.get("core_correlation_variant"):
        result["core_correlation_variant"] = True
    if "frozen_core_orbitals" in column:
        result["frozen_core_orbitals"] = column["frozen_core_orbitals"]
    markers = list(dict.fromkeys(list(column.get("footnote", "")) + source.get("footnotes", [])))
    for kind in ("active_space", "state_average"):
        if len(row[kind]) == 1:
            markers.extend(row[kind][0].get("footnote", ""))
    if markers:
        result["source_footnotes"] = {m: table["footnotes"][m] for m in dict.fromkeys(markers) if m in table["footnotes"]}
    shifts = {table["footnote_settings"][m]["level_shift_hartree"] for m in markers
              if "level_shift_hartree" in table["footnote_settings"].get(m, {})}
    if len(shifts) == 1:
        result["level_shift_hartree"] = shifts.pop()
    if len(row["active_space"]) == 1:
        active = row["active_space"][0]
        result["active_orbitals_by_irrep"] = active["counts"]
        size_notes = [table["footnotes"][m] for m in active.get("footnote", "") if m in table["footnotes"]]
        if not size_notes and len(table["footnotes"]) == 1:
            size_notes = list(table["footnotes"].values())
        sizes = {(int(m[1]), int(m[2])) for note in size_notes for m in ACTIVE_SIZE.finditer(note)}
        if len(sizes) == 1:
            electrons, orbitals = sizes.pop()
            if sum(active["counts"].values()) == orbitals:
                result["active_space"] = dict(electrons=electrons, orbitals=orbitals,
                                              orbitals_by_irrep=active["counts"], description=" ".join(size_notes))
    if len(row["state_average"]) == 1:
        result["state_average_by_irrep"] = row["state_average"][0]["counts"]
    return result


def read_crosswalk(root):
    return json.loads((root / RELATIVE_LEDGER).read_text())


def integrate_reviewed(root, records):
    """Attach direct source citations and preserve all linked variants separately.

    Rounded or differing source values and alternate settings must not silently
    replace a curated scalar benchmark energy.
    """
    ledger = read_crosswalk(root)
    transitions = {t["id"]: t for r in records if r["collection"] in NEUTRAL_COLLECTIONS
                   for _, t in state_transitions(r)}
    documents = {}
    for path, digest in ledger["document_sha256"].items():
        src = root / path
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed MR source requires crosswalk review: {path}")
        documents[path] = read_document(root, src)
    for e in ledger["rows"]:
        if e["status"] != "matched":
            continue
        document = documents[e["path"]]
        table = document["tables"][e["table"]-1]
        row = next(r for r in table["rows"] if r["row"] == e["row"])
        if (row["state"], table["basis"]) != (e["label"], e["basis"]):
            raise ValueError(f"Reviewed MR row changed: {e}")
        transition = transitions[e["assignment"]["state_id"]]
        existing = transition["results"]
        known = {location(src): item for item in existing for src in sources(item)
                 if src.get("path", "").startswith("data/cas/docx/")}
        for col_no, (column, cell) in enumerate(zip(table["columns"], row["energies"], strict=True),4):
            method = method_name(column)
            for variant, source in enumerate(cell,1):
                if "value" not in source:
                    continue
                loc = source_locator(document, e["table"], row, col_no, column, variant)
                if location(loc) in known:
                    if abs(known[location(loc)]["value"] - source["value"]) >= TOL:
                        raise ValueError(f"Existing MR measurement no longer matches its source: {loc}")
                    continue
                settings = source_settings(table, row, column, source)
                primary = [item for item in existing if not workbook_measurement(item)
                           and not item.get("multireference_variant") and item["basis"] == table["basis"]
                           and canonical_method(item["method"]) == method and type(item["value"]) in (int,float)]
                exact = [item for item in primary if equivalent(item["value"],source["value"]) == "exact"]
                # A single unambiguous source variant corroborates a primary result.
                if len(exact) == 1 and len([v for v in cell if "value" in v]) == 1 and not exact[0].get("settings") and not exact[0].get("multireference_source") and not column.get("frozen_core_orbitals"):
                    item = exact[0]
                    item["multireference_source"] = loc
                    item["settings"] = settings
                    known[location(loc)] = item
                    continue
                relationship = ("same_value_distinct_source_settings" if exact else
                                "rounded_historical_value" if any(equivalent(item["value"],source["value"]) for item in primary)
                                else "source_alternative" if primary else "additional_source_calculation")
                item = dict(observable="energy",unit="eV",method=method,basis=table["basis"],value=source["value"],
                            printed_value=source["printed_value"],source=loc,settings=settings,
                            multireference_variant=True,source_relationship=relationship)
                existing.append(item)
                known[location(loc)] = item
    return ledger
