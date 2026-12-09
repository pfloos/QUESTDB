"""Protect molecular identity against atom order and stale geometry assignments."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from geometry_matching import annotate_geometries

ROOT = Path(__file__).resolve().parents[1]


class GeometryMatchingTests(unittest.TestCase):
    def test_water_survives_rotation_translation_and_atom_reordering(self):
        water = next(g for g in json.loads((ROOT / 'data/properties/fci-geometries.json').read_text())['geometries']
                     if g['molecule'] == 'H2O')
        geometry = deepcopy(water)
        for atom in geometry['atoms']:
            x, y, z = atom['coordinates']
            atom['coordinates'] = [z + 4, -x - 3, -y + 2]
        geometry['atoms'].reverse()
        annotate_geometries(ROOT, [geometry])
        self.assertEqual(geometry['canonical_geometry_id'], 'water')

    def test_distorted_structure_cannot_retain_a_stale_canonical_link(self):
        geometry = deepcopy(json.loads((ROOT / 'data/properties/fci-geometries.json').read_text())['geometries'][0])
        self.assertIn('canonical_geometry_id', geometry)
        geometry['atoms'][0]['coordinates'][0] += 1
        annotate_geometries(ROOT, [geometry])
        self.assertNotIn('canonical_geometry_id', geometry)
        self.assertNotIn('molecule_id', geometry)
        self.assertEqual(geometry['canonical_geometry_candidates'], [])


if __name__ == '__main__':
    unittest.main()
