"""Protect utility inputs after retiring the original excitation JSON files."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from quest_data import excitation_rows, input_files, tabular_rows

NEUTRAL = ROOT / "data/json"
CHARGED = ROOT / "charged"


class UtilityReaderTests(unittest.TestCase):
    def test_dataset_directories_discover_their_collections(self):
        neutral = input_files(NEUTRAL)
        charged = input_files(CHARGED, neutral_only=False)
        self.assertEqual(len(neutral) + len(charged), 277)
        self.assertEqual(sum(len(excitation_rows(path)) for path in neutral), 1534)
        self.assertEqual(input_files(NEUTRAL, neutral_only=False), neutral)
        self.assertEqual(input_files(CHARGED), [])
        self.assertEqual({path.parent.name for path in charged}, {"valence_IPs", "core_IPs", "DIPs"})

    def test_archive_keeps_collection_relative_paths(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "manifest.json").write_text(
                '{"schema_version": 2, "files": ["MAIN/water.json", "core_IPs/water.json"]}'
            )
            self.assertEqual(input_files(directory), [directory / "MAIN/water.json"])
            self.assertEqual(input_files(directory, neutral_only=False),
                             [directory / "MAIN/water.json", directory / "core_IPs/water.json"])

    def test_neutral_table_keeps_curated_references_and_filter_fields(self):
        rows = excitation_rows(NEUTRAL / "MAIN/water.json")
        row = next(row for row in rows if row["TBE/AVTZ"] == 7.626 and row["Spin"] == 1)
        self.assertEqual(row["Size"], 1)
        self.assertEqual(row["Type"], "n3s")
        self.assertEqual(row["ADC(2.5)"], 7.512)
        self.assertEqual(row["f [LR-CC3/AVTZ]"], 0.054)

    def test_core_tabular_export_keeps_distinct_sites_and_reference_roles(self):
        rows = tabular_rows(CHARGED / "core_IPs/carbon_monoxide.json")
        references = [row for row in rows if row["Role"] == "reference" and row["Basis"] == "aug-cc-pCVTZ"]
        self.assertEqual({row["Ionized element"] for row in references}, {"C", "O"})
        self.assertEqual(len({row["State ID"] for row in references}), 2)


if __name__ == "__main__":
    unittest.main()
