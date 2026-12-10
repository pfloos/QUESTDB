from pathlib import Path
import unittest

from molecular_data import AVTZ, read_json
from property_publication import consolidate_main_strengths, finite_strengths, review_ground_absorption


ROOT = Path(__file__).resolve().parents[1]


class PropertyPublicationTest(unittest.TestCase):
    def test_main_keeps_sources_and_conflicting_values(self):
        legacy = dict(observable='oscillator_strength', method='LR-CC3', basis=AVTZ, unit='1',
                      value=0, source={'path': 'data/json/MAIN/example.json'})
        workbook = dict(legacy, source={'path': 'data/xlsx/QUEST-Main.xlsx', 'cell': 'X4'})
        conflict = dict(workbook, value=0.001)
        output = consolidate_main_strengths([legacy, workbook, conflict])
        self.assertEqual([item['value'] for item in output], [0, 0.001])
        self.assertEqual(output[0]['additional_sources'], [workbook['source']])
        self.assertNotIn('additional_sources', legacy)

    def test_published_ground_absorption(self):
        sarkar = read_json(ROOT / 'data/properties/properties-2021-strengths.json')
        sirucek = read_json(ROOT / 'data/properties/esa-ground-absorption.json')
        review = read_json(ROOT / 'data/audits/one-photon-review.json')
        review_ground_absorption(sarkar, sirucek, review)
        water = next(row for row in sarkar['records']
                     if row['molecule'] == 'Water' and row['source_state_label'] == 'B1')
        same = finite_strengths(water)[('LR-CC3', AVTZ, 'length', '1')]
        self.assertEqual(same['value'], 0.055)
        self.assertEqual(same['additional_sources'][0]['supplement_doi'], sirucek['source']['supplement_doi'])

        rows = {(row['molecule'], row['final_state_label']): row for row in sirucek['transitions']}
        self.assertNotIn(('LR-CC3', AVTZ, 'length', '1'), finite_strengths(rows['Water', '1B1']))
        self.assertFalse(any(result['value'] == 0 for result in finite_strengths(rows['Water', '1A2']).values()))
        self.assertTrue(any(result['value'] == 0 for result in finite_strengths(rows['Diazirine', '1B2']).values()))
        different = finite_strengths(rows['Diazirine', '1B1'])[('LR-CC3', AVTZ, 'velocity', '1')]
        self.assertEqual(different['value'], 0.003)
        self.assertTrue(any(result['observable'] == 'energy' for result in rows['Water', '1A2']['results']))
