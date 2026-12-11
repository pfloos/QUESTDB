"""Validate molecular shape and the scientific invariants shared by collections."""
from functools import lru_cache
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from molecular_data import ENERGY_DECIMALS, format_energy, read_json
from notation import state_notation


@lru_cache(maxsize=1)
def molecular_validator():
    path = Path(__file__).resolve().parents[1] / 'data/schema/molecule-v2.schema.json'
    schema = json.loads(path.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def property_dataset_entries(dataset):
    """Flatten a source archive without modifying its scientific values."""
    if "molecules" in dataset:
        return [{**entry, "canonical_geometry_id": molecule["canonical_geometry_id"]}
                for molecule in dataset["molecules"]
                for entry in molecule["states"] + molecule["transitions"]]
    return dataset["records"] if "records" in dataset else dataset["transitions"]


def validate_property_records(root, records):
    """Check that reviewed links resolve to source records at the assigned geometry."""
    datasets = {}
    for record in records:
        state_geometries = {}
        for transition in record['transitions']:
            for key in ('initial_state_id', 'final_state_id'):
                state_geometries.setdefault(transition[key], set()).add(transition['geometry_id'])
        targets = [(state, state_geometries.get(state['id'], set())) for state in record['states']]
        targets.extend((transition, {transition['geometry_id']}) for transition in record['transitions'])
        seen = set()
        for target, geometries in targets:
            for link in target.get('property_records', []):
                path, identifier = link['path'], link['record_id']
                identifier_key = (path, identifier)
                if identifier_key in seen or link['geometry_id'] not in geometries:
                    raise ValueError(f'Invalid or repeated property record link: {identifier}')
                seen.add(identifier_key)
                if path not in datasets:
                    dataset = read_json(root / path)
                    entries = property_dataset_entries(dataset)
                    source_geometries = {}
                    if Path(path).name.startswith('esa-'):
                        source_geometries = {item['id']: item['canonical_geometry_id'] for item in
                                             read_json(root / 'data/properties/esa-geometries.json')['geometries']}
                    datasets[path] = {item['id']: item.get('canonical_geometry_id') or
                                      source_geometries.get(item['geometry_id']) for item in entries}
                if datasets[path].get(identifier) != link['geometry_id']:
                    raise ValueError(f'Property source record or geometry mismatch: {path}#{identifier}')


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
