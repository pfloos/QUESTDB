"""Source-table coverage and scientific guardrails for interactive properties."""
from collections import Counter
import json
from pathlib import Path
import unittest
from property_table_views import tpa_view, chrayteh_view, software_view, chrayteh_supplement_view, construction_view

ROOT = Path(__file__).resolve().parents[1]

def read(name):
    return json.loads((ROOT/"data/properties"/(name+".json")).read_text())

class PropertyTableViewTests(unittest.TestCase):
    def test_two_photon_projection(self):
        raw=read("naim-2024-two-photon")
        view=tpa_view(raw)
        self.assertEqual(view["tables"],raw["tables"])
        self.assertEqual(view["exclusions"],raw["exclusions"])
        self.assertEqual(len(view["records"]),143)
        measurements=[r for row in view["records"] for r in row["results"]]
        self.assertEqual(len(measurements),2212)
        self.assertEqual(sum(len(r.get("additional_sources",[])) for r in measurements),24)
        self.assertTrue(any(r["value"] is None and r["printed_value"]=="inf" for r in measurements))
        self.assertTrue(all(r["excluded_from_statistics"] for r in measurements if r.get("flags")))
        self.assertEqual({r["gauge"] for r in measurements if r["observable"]=="two_photon_transition_strength"},
                         {"length","velocity","unreported"})
        self.assertTrue(all(r["source"]["doi"] in {raw["publication_doi"],raw["supplement_doi"]} for r in measurements))

    def test_basis_series_projection(self):
        raw=read("chrayteh-2021-main")
        view=chrayteh_view(raw)
        self.assertEqual(view["tables"],raw["tables"])
        self.assertEqual(len(view["records"]),50)
        measurements=[r for row in view["records"] for r in row["results"]]
        self.assertEqual(len(measurements),1758)
        self.assertEqual(sum("uncertainty" in r for r in measurements),99)
        self.assertEqual(sum(r.get("excluded_from_statistics",False) for r in measurements),3)
        self.assertTrue(all(r["source"]["doi"]==raw["publication_doi"] for r in measurements))
        self.assertEqual({r["observable"] for r in measurements},
                         {"energy","oscillator_strength","dipole_moment","dipole_moment_magnitude"})

    def test_other_source_tables(self):
        names=("properties-2021-ground-dipoles","properties-2021-excited-dipoles","properties-2021-excitation-energies","properties-2021-strengths")
        datasets={n:{r["id"]:r for r in read(n)["records"]} for n in names}
        for source,project,expected in (
            ("properties-2021-software-comparisons",software_view,810),
            ("chrayteh-2021-supplement",chrayteh_supplement_view,468),
            ("properties-2021-reference-construction",lambda x:construction_view(x,datasets),491)
        ):
            raw=read(source)
            view=project(raw)
            self.assertEqual(raw["tables"],view["tables"])
            self.assertFalse(view["source"]["comparison_enabled"])
            self.assertEqual(sum(len(r["results"]) for r in view["records"]),expected)
            for r in view["records"]:
                keys=[(x["method"],x["basis"],x["observable"],x.get("gauge"),x.get("settings",{}).get("orbital_response")) for x in r["results"]]
                self.assertEqual(len(keys),len(set(keys)))
