"""Validate all valence-state bindings against the maintained molecular documents."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from catalog import state_id
from molecular_data import valence_references

BASES = ["6-31+G*", "aug-cc-pVDZ", "aug-cc-pVTZ", "aug-cc-pVQZ"]


def main():
    data = json.loads((ROOT / 'data/valence-state-metadata.json').read_text())
    seen = set()
    differences = []
    sectors = {'IP': 0, 'Satellite': 0}
    for sid, source in valence_references(ROOT / 'data/molecular', BASES):
        path, sector, root = (source[key] for key in ('path', 'sector', 'root'))
        values = source['values']
        state = data['states'][sid]
        seen.add(sid)
        sectors[sector] += 1
        if sid != state_id(path, sector, root) or (state['source_file'], state['sector'], state['root']) != (path, sector, root):
            raise ValueError('Changed source state identity')
        binding = state['reference_binding']
        if BASES != binding['basis_order'] or values != binding['repository_values']:
            raise ValueError(f'Repository reference changed since assignment: {path}, {sector}, {root}')
        if sum(a is not None and a == b for a,b in zip(values,binding['published_values'])) < 3:
            raise ValueError('Insufficient independent basis agreement')
        if state['multiplicity'] != 2 or not state['source']['published_table']:
            raise ValueError('Incomplete state description')
        configuration = state['configuration']
        if configuration['electron_number_change'] != -1 and not state['source_label_review_notes']:
            raise ValueError('Invalid electron count silently accepted')
        for basis,a,b in zip(binding['basis_order'],values,binding['published_values']):
            if a != b:
                differences.append((sid,basis,a,b))
    reported = [(d['state_id'],d['basis'],d['repository_value'],d['published_value']) for d in data['reference_disagreements']]
    if sorted(reported) != sorted(differences) or seen != set(data['states']) or sectors != {'IP':58,'Satellite':42}:
        raise ValueError('Incomplete charged-state coverage or difference ledger')
    print('Validated all 58 IP and 42 satellite assignments; source differences remain explicit.')


if __name__ == '__main__':
    main()
