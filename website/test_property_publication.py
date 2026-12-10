from pathlib import Path
import unittest

from molecular_data import AVTZ, read_json
from property_publication import (add_water_basis_study, consolidate_main_strengths, finite_strengths,
                                  review_ground_absorption)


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

    def test_water_basis_study_retains_all_source_cells(self):
        sarkar = read_json(ROOT / 'data/properties/properties-2021-strengths.json')
        sirucek = read_json(ROOT / 'data/properties/esa-ground-absorption.json')
        table = read_json(ROOT / 'data/properties/properties-2021-water-s18.json')
        review = read_json(ROOT / 'data/audits/one-photon-review.json')
        add_water_basis_study(sarkar, table)
        review_ground_absorption(sarkar, sirucek, review)
        water = [row for row in sarkar['records'] if row['molecule'] == 'Water']
        s18 = [result for row in water for result in row['results'] if result['source']['table'] == 'S18']
        repeated = [result for row in water for result in row['results']
                    if any(source['table'] == 'S18' for source in result.get('additional_sources', []))]
        self.assertEqual(len(s18), 102)
        self.assertEqual(len(repeated), 36)
        self.assertEqual(sum(result['basis'] == 'aug-cc-pV5Z' for result in s18), 30)
        self.assertEqual(sum(any(source['supplement_doi'] == sirucek['source']['supplement_doi']
                                 for source in result.get('additional_sources', [])) for result in s18), 12)
        b1 = next(row for row in water if row['source_state_label'] == 'B1')
        self.assertEqual(finite_strengths(b1)[('LR-CC3', 'aug-cc-pV5Z', 'length', '1')]['printed_value'], '0.052')
