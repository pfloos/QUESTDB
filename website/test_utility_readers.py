"""Protect utility inputs after retiring the original excitation JSON files."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from quest_data import excitation_rows, input_files, tabular_rows

MOLECULAR = ROOT / "data/molecular"


class UtilityReaderTests(unittest.TestCase):
    def test_collection_root_discovers_neutral_and_charged_files(self):
        neutral = input_files(MOLECULAR)
        all_files = input_files(MOLECULAR, neutral_only=False)
        self.assertEqual(len(all_files), 277)
        self.assertEqual(sum(len(excitation_rows(path)) for path in neutral), 1534)

    def test_neutral_table_keeps_curated_references_and_filter_fields(self):
        rows = excitation_rows(MOLECULAR / "MAIN/water.json")
        row = next(row for row in rows if row["TBE/AVTZ"] == 7.626 and row["Spin"] == 1)
        self.assertEqual(row["Size"], 1)
        self.assertEqual(row["Type"], "n3s")
        self.assertEqual(row["ADC(2.5)"], 7.512)
        self.assertEqual(row["f [LR-CC3/AVTZ]"], 0.054)

    def test_core_tabular_export_keeps_distinct_sites_and_reference_roles(self):
        rows = tabular_rows(MOLECULAR / "core_IPs/carbon_monoxide.json")
        references = [row for row in rows if row["Role"] == "reference" and row["Basis"] == "aug-cc-pCVTZ"]
        self.assertEqual({row["Ionized element"] for row in references}, {"C", "O"})
        self.assertEqual(len({row["State ID"] for row in references}), 2)


if __name__ == "__main__":
    unittest.main()
