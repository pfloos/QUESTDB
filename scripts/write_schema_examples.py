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


def example(record, scope):
    record = deepcopy(record)
    transitions = record['transitions']
    if scope == 'neutral':
        transitions = transitions[:1]
    elif scope == 'valence':
        transitions = [next(t for t in transitions if t['process'] == process)
                       for process in ['valence_ionization', 'satellite_ionization']]
    for transition in transitions:
        transition['references'] = [r for r in transition['references'] if r['basis'] in {'aug-cc-pVTZ','aug-cc-pCVTZ'}][:1]
        if scope == 'core':
            transition['results'] = [r for r in transition['results'] if r['method'] in {'G0W0@PBEh', 'evGF2@HF', 'qsGF2'}]
        elif scope == 'dip':
            transition['results'] = [r for r in transition['results'] if r['method'] == 'TDA dynBSE@GW']
        else:
            transition['results'] = [r for r in transition['results'] if r['basis'] == 'aug-cc-pVTZ'][:1]
        transition['properties'] = transition['properties'][:1]
    identifiers = {t[key] for t in transitions for key in ['initial_state_id', 'final_state_id']}
    record['states'] = [state for state in record['states'] if state['id'] in identifiers]
    for state in record['states']:
        state['properties'] = state['properties'][:1]
    record['transitions'] = transitions
    record['example_note'] = 'Selected source-backed states and methods for schema documentation; not the complete molecular dataset.'
    validate_molecule(record)
    return json.dumps(record, ensure_ascii=False, indent=2) + '\n'


def main():
    check = '--check' in sys.argv
    destination = ROOT / 'docs/examples'
    destination.mkdir(exist_ok=True)
    files = [('MAIN/water.json', 'neutral'), ('valence_IPs/water.json', 'valence'),
             ('core_IPs/carbon_monoxide.json', 'core'), ('DIPs/water.json', 'dip')]
    with ZipFile(ROOT / 'site/data/v2/QUESTDB-v2.zip') as archive:
        for source, scope in files:
            text = example(json.loads(archive.read(source)), scope)
            path = destination / f'molecule-v2-{scope}.json'
            if check:
                if not path.exists() or path.read_text() != text:
                    raise ValueError(f'Stale schema example: run python -P scripts/write_schema_examples.py ({path.name})')
            else:
                path.write_text(text)
    print(('Checked' if check else 'Wrote') + ' four validated, source-backed molecular schema examples.')


if __name__ == '__main__':
    main()
