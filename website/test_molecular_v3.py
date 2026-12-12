"""Regression checks for state ownership, record grouping and exact reconstruction."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator, ValidationError

from molecular_v3 import canonical_key, measurement_counts, readable_json, to_v2, to_v3
from molecular_data import normalized_molecule, format_energy


ROOT = Path(__file__).resolve().parents[1]


class MolecularV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometries = json.loads((ROOT / "geometries/registry.json").read_text())["geometries"]
        schema = json.loads((ROOT / "data/schema/molecule-v3.schema.json").read_text())
        cls.validator = Draft202012Validator(schema)

    def convert(self, path):
        v3 = json.loads((ROOT / path).read_text())
        self.assertEqual(v3["schema_version"], 3)
        source = to_v2(v3)
        self.validator.validate(v3)
        decoded = json.loads(readable_json(v3))
        self.assertEqual(canonical_key(to_v2(decoded)), canonical_key(source))
        self.assertEqual(canonical_key(to_v3(source, self.geometries)), canonical_key(v3))
        return source, v3

    def test_neutral_water_grouping_and_source_roles(self):
        source, v3 = self.convert("data/json/MAIN/water.json")
        state = next(state for state in v3["states"] if state["id"] == "3796fc1fe878f20367e1")
        self.assertEqual(state["label"], "¹B₁")
        self.assertEqual(state["label_latex"], "^1B_1")
        self.assertEqual(state["properties"]["single_excitation_percent"]["unit"], "%")
        transition, = state["transitions"]
        self.assertEqual((transition["from"], transition["to"]), ("gs", state["id"]))
        cc3 = [result for result in transition["energies"]["calculations"]
               if result["method"] == "CC3" and result["basis"] == "aug-cc-pVTZ"]
        self.assertEqual(len(cc3), 1)
        self.assertEqual(cc3[0]["value"], 7.605)
        self.assertGreaterEqual(len(cc3[0]["sources"]), 2)
        self.assertEqual(transition["property_records"], source["transitions"][0]["property_records"])
        counts = measurement_counts(v3)
        self.assertLess(counts["measurements"], counts["source_occurrences"])
        self.assertLess(len(readable_json(v3).splitlines()), len(json.dumps(source, indent=2).splitlines()))

    def test_active_space_profiles_and_variants(self):
        _, v3 = self.convert("data/json/TM/CuH.json")
        settings = v3["calculation_settings"]
        self.assertTrue(settings["active_spaces"])
        profiles = list(settings["profiles"].values())
        self.assertTrue(any(profile.get("ipea_shift_hartree") == 0.25 for profile in profiles))
        self.assertTrue(any(profile.get("ipea_shift_hartree") == 0.0 for profile in profiles))
        self.assertGreater(sum("active_space_ref" in profile for profile in profiles),
                           len(settings["active_spaces"]))

    def test_fluorescence_belongs_to_initial_excited_state(self):
        _, v3 = self.convert("data/json/MAIN/formaldehyde.json")
        fluorescence, = [(state, transition) for state in v3["states"] for transition in state["transitions"]
                         if transition["process"] == "fluorescence"]
        state, transition = fluorescence
        self.assertEqual(transition["from"], state["id"])
        self.assertEqual(transition["to"], "gs")
        self.assertIn("formaldehyde_ES", v3["geometries"])

    def test_charged_and_neutral_examples_round_trip(self):
        for scope in ("neutral", "valence", "core", "dip"):
            with self.subTest(scope=scope):
                self.convert(f"docs/examples/molecule-v3-{scope}.json")

    def test_legacy_display_is_derivable_and_not_a_measurement(self):
        v3 = json.loads((ROOT / "docs/examples/molecule-v3-core.json").read_text())
        transition = next(t for state in v3["states"] for t in state["transitions"])
        result = transition["energies"]["calculations"][0]
        value = result["value"]
        legacy = deepcopy(v3)
        legacy["schema_revision"] = 0
        old = next(t for state in legacy["states"] for t in state["transitions"])
        old["energies"]["calculations"][0]["printed_value"] = format_energy(value, 2)
        self.assertEqual(canonical_key(normalized_molecule(legacy)), canonical_key(to_v2(v3)))
        # Current schema rejects the redundant field even though source metadata remains extensible.
        legacy["schema_revision"] = 1
        with self.assertRaises(ValidationError):
            self.validator.validate(legacy)
        legacy["schema_revision"] = 0
        old["energies"]["calculations"][0]["printed_value"] = "not a generated display"
        with self.assertRaisesRegex(ValueError, "Non-redundant"):
            normalized_molecule(legacy)

    def test_conflicting_values_and_settings_stay_independent(self):
        record = to_v2(json.loads((ROOT / "docs/examples/molecule-v3-neutral.json").read_text()))
        transition = record["transitions"][0]
        original = transition["results"][0]
        duplicate = deepcopy(original)
        duplicate["source"]["field"] = "second source"
        different_value = deepcopy(original)
        different_value["value"] += 0.01
        different_setting = deepcopy(original)
        different_setting["settings"] = {"frozen_core_orbitals": 2}
        transition["results"] = [original, different_value, duplicate, different_setting]
        v3 = to_v3(record, self.geometries)
        rows = next(t for state in v3["states"] for t in state["transitions"])["energies"]["calculations"]
        self.assertEqual(len(rows), 3)
        self.assertEqual([cite["position"] for cite in rows[0]["sources"]], [0, 2])
        self.assertEqual(canonical_key(to_v2(v3)), canonical_key(record))


if __name__ == "__main__":
    unittest.main()
