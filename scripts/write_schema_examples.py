"""Write small, validated examples selected from the current molecular export.

Run after website/build.py --with-workbooks. Use --check in CI.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from validation import validate_molecule
from molecular_v3 import to_v2, to_v3, readable_json
from jsonschema import Draft202012Validator


def example(record, scope):
    record = deepcopy(record)
    transitions = record['transitions']
    if scope == 'neutral':
        transitions = transitions[:1]
    elif scope == 'property':
        from molecular_data import state_transitions
        transitions = [next(t for _,t in state_transitions(record) if any(i['observable']=='oscillator_strength' and i['value'] is not None and i['value']>0 for i in t['properties']))]
    elif scope == 'multireference':
        transitions = [next(t for t in transitions if any(i.get('multireference_variant') for i in t['results']))]
    elif scope == 'valence':
        transitions = [next(t for t in transitions if t['process'] == process)
                       for process in ['valence_ionization', 'satellite_ionization']]
    for transition in transitions:
        transition['references'] = [r for r in transition['references'] if r['basis'] in {'aug-cc-pVTZ','aug-cc-pCVTZ'}][:1]
        if scope == 'core':
            transition['results'] = [r for r in transition['results'] if r['method'] in {'G0W0@PBEh', 'evGF2@HF', 'qsGF2'}]
        elif scope == 'multireference':
            primary=[r for r in transition['results'] if r.get('multireference_source') and not r.get('multireference_variant')]
            alternate=[r for r in transition['results'] if r.get('multireference_variant')]
            transition['results']=primary[:2]+alternate[:4]
        elif scope == 'dip':
            transition['results'] = [r for r in transition['results'] if r['method'] == 'TDA dynBSE@GW']
        else:
            transition['results'] = [r for r in transition['results'] if r['basis'] == 'aug-cc-pVTZ'][:1]
        if scope == 'property':
            transition['properties'] = [r for r in transition['properties'] if r['observable']=='oscillator_strength']
        else:
            transition['properties'] = transition['properties'][:1]
    identifiers = {t[key] for t in transitions for key in ['initial_state_id', 'final_state_id']}
    record['states'] = [state for state in record['states'] if state['id'] in identifiers]
    for state in record['states']:
        state['properties'] = state['properties'][:1]
    record['transitions'] = transitions
    record['example_note'] = 'Selected source-backed states and methods for schema documentation; not the complete molecular dataset.'
    validate_molecule(record)
    geometry = json.loads((ROOT / 'geometries/registry.json').read_text())['geometries']
    v3 = to_v3(record, geometry)
    Draft202012Validator(json.loads((ROOT / 'data/schema/molecule-v3.schema.json').read_text())).validate(v3)
    return readable_json(v3) + '\n'


def main():
    check = '--check' in sys.argv
    destination = ROOT / 'docs/examples'
    destination.mkdir(exist_ok=True)
    files = [('MAIN/water.json', 'neutral'), ('valence_IPs/water.json', 'valence'),
             ('core_IPs/carbon_monoxide.json', 'core'), ('DIPs/water.json', 'dip'),
             ('MAIN/water.json', 'property'), ('MAIN/acetaldehyde.json','multireference')]
    with ZipFile(ROOT / 'site/data/v3/QUESTDB-v3.zip') as archive:
        for source, scope in files:
            text = example(to_v2(json.loads(archive.read(source))), scope)
            path = destination / f'molecule-v3-{scope}.json'
            if check:
                if not path.exists() or path.read_text() != text:
                    raise ValueError(f'Stale schema example: run python -P scripts/write_schema_examples.py ({path.name})')
            else:
                path.write_text(text)
    print(('Checked' if check else 'Wrote') + ' six validated, source-backed molecular schema examples.')


if __name__ == '__main__':
    main()
