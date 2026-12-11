from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from molecular_data import AVTZ, read_json
from property_publication import (add_water_basis_study, consolidate_property_sources, finite_strengths,
                                  publish_property_datasets, review_ground_absorption, review_esa_basis_repeats)


ROOT = Path(__file__).resolve().parents[1]


class PropertyPublicationTest(unittest.TestCase):
    def test_main_keeps_sources_and_conflicting_values(self):
        legacy = dict(observable='oscillator_strength', method='LR-CC3', basis=AVTZ, unit='1',
                      value=0, source={'path': 'data/json/MAIN/example.json'})
        workbook = dict(legacy, source={'path': 'data/xlsx/QUEST-Main.xlsx', 'cell': 'X4'})
        conflict = dict(workbook, value=0.001)
        output = consolidate_property_sources([legacy, workbook, conflict])
        self.assertEqual([item['value'] for item in output], [0, 0.001])
        self.assertEqual(output[0]['additional_sources'], [workbook['source']])
        self.assertNotIn('additional_sources', legacy)

    def test_diagnostics_keep_calculation_settings_and_source_precision(self):
        legacy = dict(observable='single_excitation_percent', method='CC3', basis=AVTZ, unit='%',
                      value=90.5, source={'path': 'data/json/BIO/example.json'})
        workbook = dict(legacy, source={'path': 'data/xlsx/QUEST-Bio.xlsx', 'cell': 'X4'}, printed_value='90.50')
        different_settings = dict(workbook, settings={'frozen_core': True})
        output = consolidate_property_sources([legacy, workbook, different_settings])
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0]['additional_sources'][0]['printed_value'], '90.50')
        self.assertEqual(output[1], different_settings)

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

    def test_esa_s38_repeats_and_disputed_values_preserved(self):
        data=read_json(ROOT/'data/properties/esa-ground-geometry.json')
        record,=[r for r in data['transitions'] if r['id']=='esa-d2b7fc19d4470727']
        count=len(record['results'])
        review_esa_basis_repeats(data)
        self.assertEqual(len(record['results']),count-16)
        citations=[s for r in record['results'] for s in r.get('additional_sources',[]) if s['table']=='S38']
        alternatives=[s for r in record['results'] for s in r.get('reported_alternatives',[]) if s['table']=='S38']
        self.assertEqual(len(citations),14)
        self.assertEqual(sorted(s['value'] for s in alternatives),[-0.001,0.001])

    def test_published_water_strengths_and_dipoles(self):
        with TemporaryDirectory() as directory:
            publish_property_datasets(ROOT, Path(directory))
            strengths = read_json(Path(directory) / 'properties-2021-strengths.json')
            dipoles = read_json(Path(directory) / 'properties-2021-excited-dipoles.json')

        water_strengths = {row['source_state_label']: finite_strengths(row)
                           for row in strengths['records'] if row['molecule'] == 'Water'}
        b1 = water_strengths['B1']
        self.assertNotIn(('LR-CCSDT', 'aug-cc-pV5Z', 'length', '1'), b1)
        self.assertEqual(b1[('EOM-CC2', 'aug-cc-pVQZ', 'length', '1')]['value'], 0.056)
        a1 = water_strengths['A1'][('LR-CCSD', AVTZ, 'length', '1')]
        self.assertEqual(a1['value'], 0.099)
        self.assertEqual(a1['reported_alternatives'][0]['printed_value'], '0.098')

        results = [result for row in dipoles['records'] if row['molecule'] == 'Water'
                   for result in row['results'] if result['observable'] == 'dipole_moment']
        additions = [result for result in results if result['source']['table'] in ('S21', 'S22')]
        self.assertEqual(len(additions), 81)
        self.assertEqual({result['representation'] for result in additions}, {'signed_component'})
        difference = next(result for result in results if result.get('reported_alternatives'))
        self.assertEqual(difference['value'], -1.265)
        self.assertEqual(difference['reported_alternatives'][0]['printed_value'], '-1.264')
