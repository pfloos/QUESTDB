"""Validate molecular shape and the scientific invariants shared by collections."""
from functools import lru_cache
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from molecular_data import ENERGY_DECIMALS, format_energy
from notation import state_notation


@lru_cache(maxsize=1)
def molecular_validator():
    path = Path(__file__).resolve().parents[1] / 'data/schema/molecule-v2.schema.json'
    schema = json.loads(path.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_molecule(record):
    molecular_validator().validate(record)
    states = {state['id']: state for state in record['states']}
    if len(states) != len(record['states']) or 'gs' not in states:
        raise ValueError('State IDs must be unique and include the document-local initial state')
    if states['gs']['charge'] != record['reference_charge']:
        raise ValueError('Initial-state charge differs from the molecular reference charge')
    ids = set()
    charge_changes = {'valence_ionization': 1, 'satellite_ionization': 1,
                      'core_ionization': 1, 'double_ionization': 2}
    for state in states.values():
        if state['spatial_symmetry'] is not None:
            notation = state_notation(state['label'], state['multiplicity'])
            if any(state[key] != value for key, value in notation.items()):
                raise ValueError(f'Inconsistent canonical state notation: {state["id"]}')
    for transition in record['transitions']:
        if transition['id'] in ids:
            raise ValueError('Transition IDs must be unique')
        ids.add(transition['id'])
        if any(transition[key] not in states for key in ['initial_state_id', 'final_state_id']):
            raise ValueError('Transition refers to an unknown electronic state')
        initial, final = (states[transition[key]] for key in ['initial_state_id', 'final_state_id'])
        expected = charge_changes.get(transition['process'], 0)
        if final['charge'] - initial['charge'] != expected:
            raise ValueError(f'Incorrect charge change for {transition["process"]}')
        if transition['process'] == 'core_ionization' and not final.get('ionization'):
            raise ValueError('Core-ionization target has no orbital/site description')
        digits = ENERGY_DECIMALS[record['collection']]
        for item in transition['references'] + transition['results']:
            if item['observable'] == 'energy' and item['value'] is not None:
                if item.get('printed_value') != format_energy(item['value'], digits):
                    raise ValueError(f'Incorrect energy presentation ({digits} decimals): {transition["id"]}')
