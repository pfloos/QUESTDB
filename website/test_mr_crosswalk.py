"""Verify direct source locators and protect the primary scalar benchmark."""
from collections import Counter
from pathlib import Path
import unittest

from molecular_data import molecular_documents, state_transitions, curated
from mr_crosswalk import read_crosswalk, eligible, equivalent, location, sources
from multireference import read_document

ROOT = Path(__file__).resolve().parents[1]


class MultireferenceCrosswalkTests(unittest.TestCase):
    def test_precision_aware_agreement(self):
        self.assertEqual(equivalent(5.15, 5.153), "rounded_hundredth")
        self.assertEqual(equivalent(5.153, 5.153), "exact")
        self.assertIsNone(equivalent(5.151, 5.153))
        self.assertFalse(eligible([dict(method=m, agreement="rounded_hundredth") for m in ("CASPT2", "CASSCF")]))
        self.assertTrue(eligible([dict(method=m, agreement="exact") for m in ("CASPT2", "CASSCF")]))
        self.assertEqual(list(curated([{"source": {"path":"data/cas/docx/a.docx"}, "multireference_variant":True}])), [])

    def test_linked_variants_reproduce_source_locator(self):
        ledger = read_crosswalk(ROOT)
        states = {t["id"]:t for r in molecular_documents(ROOT) for _,t in state_transitions(r)}
        docs = {}
        counts = Counter()
        for entry in ledger["rows"]:
            if entry["status"] != "matched":
                continue
            path = entry["path"]
            if path not in docs:
                docs[path] = read_document(ROOT,ROOT/path)
            table = docs[path]["tables"][entry["table"]-1]
            row = next(r for r in table["rows"] if r["row"]==entry["row"])
            t = states[entry["assignment"]["state_id"]]
            links = {location(s):m for m in t["results"] for s in sources(m)}
            for col,cell in enumerate(row["energies"],4):
                for variant,value in enumerate(cell,1):
                    if "value" not in value:
                        continue
                    match = links[path,entry["table"],row["row"],col,variant]
                    self.assertLess(abs(match["value"]-value["value"]),0.00051)
                    self.assertEqual(match["basis"],table["basis"])
                    counts["linked"]+=1
        self.assertEqual(counts["linked"], ledger["counts"]["variants"]["matched"])

    def test_source_notes_and_unmatched_rows_remain_explicit(self):
        rows = read_crosswalk(ROOT)["rows"]
        b = [r for r in rows if r["path"].endswith("benzoquinone_mrpt.docx") and "term_source_note" in r]
        self.assertEqual(len(b),2)
        self.assertTrue(all(r["status"]=="matched" for r in b))
        n = [r for r in rows if r["path"].endswith("nitrous_acid_mrpt.docx")]
        self.assertEqual(len(n),2)
        self.assertEqual(n[0]["assignment"]["state_id"],n[1]["assignment"]["state_id"])
        c = next(r for r in rows if r["path"].endswith("cno_mrpt.docx") and r["row"]==9)
        self.assertNotIn("assignment", c)
