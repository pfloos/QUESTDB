"""Regressions for state notation, incomplete assignments and physical charge."""
import unittest
import json
from pathlib import Path
import re

from jsonschema import ValidationError
from notation import state_notation, transition_character
from validation import validate_molecule
from molecular_data import ENERGY_DECIMALS, format_energy


def molecule():
    notation = state_notation(r'^2\\Pi_u', 2)
    return dict(schema_version=2, schema_revision=1, collection='RAD', molecule_id='CO+',
                name='Carbon monoxide cation', formula='CO+', reference_charge=1,
                states=[dict(id='gs', label='Ground state', charge=1, multiplicity=None,
                             spatial_symmetry=None, symmetry_root=None, properties=[]),
                        dict(id='excited', charge=1, multiplicity=2, properties=[], **notation)],
                transitions=[dict(id='transition', initial_state_id='gs', final_state_id='excited',
                    geometry_id='CO+', process='vertical_excitation',
                    orbital_character=transition_character(None), references=[], properties=[],
                    results=[dict(observable='energy', value=7.123, printed_value='7.123', unit='eV',
                                  method='CC3', basis='aug-cc-pVTZ', source=dict(path='example.xlsx', cell='D4'))])])


class NotationTests(unittest.TestCase):
    def test_explicit_cation_charges_match_repository_tex(self):
        root = Path(__file__).resolve().parents[1]
        entries = json.loads((root / 'geometries/registry.json').read_text())['geometries']
        sources = set()
        for entry in entries.values():
            if 'charge_source' not in entry:
                continue
            source = entry['charge_source']
            text = (root / source['path']).read_text().splitlines()[source['line'] - 1]
            self.assertEqual(int(re.search(r'Charge:\s*([+-]?\d+)', text)[1]), entry['charge'])
            sources.add(source['line'])
        tex = (root / 'geometries/TeX/QUEST-geometries.tex').read_text().splitlines()
        self.assertEqual(sources, {i+1 for i,line in enumerate(tex) if 'Charge:' in line})

    def test_equivalent_source_spellings_and_fluorescence(self):
        expected = state_notation(r'^1\Sigma_u^-', 1)
        self.assertEqual(state_notation('^1Sigma_u^-  [F]', 1), expected)
        self.assertEqual(state_notation(r'^1 \\Sigma_u^-', 1), expected)
        self.assertNotEqual(state_notation(r'^1\Sigma_u^+', 1), expected)
        self.assertNotEqual(state_notation(r'^1\Sigma_g^-', 1), expected)

    def test_prime_notation_is_not_a_reflection_sign(self):
        value = state_notation("^1A^'' [F]", 1)
        self.assertEqual(value['label'], "^1A^''")
        self.assertEqual(value['spatial_symmetry']['primes'], 2)
        self.assertIsNone(value['spatial_symmetry']['reflection'])

    def test_source_roots_are_explicit_and_never_inferred(self):
        self.assertEqual(state_notation('2 ^2B_1', 2)['symmetry_root'], 2)
        self.assertIsNone(state_notation('^2B_1', 2)['symmetry_root'])
        with self.assertRaises(ValueError):
            state_notation('^3B_1', 2)

    def test_mixed_and_ambiguous_character_codes(self):
        value = transition_character('n3p/ppi')
        self.assertEqual(value['kind'], 'mixed')
        self.assertEqual(len(value['components']), 2)
        self.assertEqual(transition_character('p3s ')['components'][0]['initial_orbitals'], ['pi'])
        for code, initial in [('pis', 'pi'), ('ns', 'n')]:
            self.assertEqual(transition_character(code)['components'], [
                dict(initial_orbitals=[initial], final_orbitals=['sigma']),
            ])
        self.assertEqual(transition_character('ppi/nsp')['status'], 'unresolved')
        self.assertEqual(transition_character(None)['status'], 'unreported')
        self.assertEqual(transition_character('n.d.')['status'], 'unreported')


class MolecularValidationTests(unittest.TestCase):
    def test_excitation_of_a_cation_is_charge_conserving(self):
        validate_molecule(molecule())

    def test_incorrect_ionization_charge_is_rejected(self):
        data = molecule()
        data['transitions'][0]['process'] = 'valence_ionization'
        with self.assertRaisesRegex(ValueError, 'charge change'):
            validate_molecule(data)
        data['states'][1]['charge'] = 2
        validate_molecule(data)

    def test_collection_energy_precision_and_decimal_ties(self):
        self.assertEqual(format_energy(539.865, ENERGY_DECIMALS["core_IPs"]), "539.87")
        self.assertEqual(format_energy(15.2375, ENERGY_DECIMALS["valence_IPs"]), "15.238")
        self.assertEqual(format_energy(7.5, ENERGY_DECIMALS["RAD"]), "7.500")
        data = molecule()
        data["transitions"][0]["results"][0]["printed_value"] = "7.12"
        with self.assertRaisesRegex(ValueError, "3 decimals"):
            validate_molecule(data)

    def test_missing_basis_needs_explicit_review_status(self):
        data = molecule()
        result = data['transitions'][0]['results'][0]
        result['basis'] = None
        with self.assertRaises(ValidationError):
            validate_molecule(data)
        result.update(basis_status='unresolved', basis_source_label='AVT2')
        validate_molecule(data)

    def test_units_ids_and_quantum_numbers_are_checked(self):
        cases = []
        data = molecule(); data['transitions'][0]['results'][0]['unit'] = 'hartree'; cases.append(data)
        data = molecule(); data['transitions'][0]['final_state_id'] = 'missing'; cases.append(data)
        data = molecule(); data['states'][1]['spatial_symmetry']['inversion'] = 'g'; cases.append(data)
        data = molecule(); data['transitions'][0]['results'][0]['value'] = True; cases.append(data)
        for data in cases:
            with self.subTest(data=data), self.assertRaises((ValueError, ValidationError)):
                validate_molecule(data)


if __name__ == '__main__':
    unittest.main()
