"""Validate all valence-state bindings against the committed JSON arrays."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from catalog import state_id


def main():
    data = json.loads((ROOT / 'data/valence-state-metadata.json').read_text())
    seen = set()
    differences = []
    sectors = {'IP': 0, 'Satellite': 0}
    for path in (ROOT / 'charged/valence_IPs').glob('*.json'):
        source = path.relative_to(ROOT).as_posix()
        for sector, entries in json.loads(path.read_text()).items():
            energies = next(item['sCI']['Energy'] for item in entries if 'sCI' in item)
            for i in range(max(len(values) for values in energies.values())):
                sid = state_id(source, sector, i + 1)
                state = data['states'][sid]
                seen.add(sid)
                sectors[sector] += 1
                if (state['source_file'], state['sector'], state['root']) != (source, sector, i + 1):
                    raise ValueError('Changed source state identity')
                binding = state['reference_binding']
                values = [energies.get(basis, [])[i] if len(energies.get(basis, [])) > i else None
                          for basis in binding['basis_order']]
                if values != binding['repository_values']:
                    raise ValueError(f'Repository reference changed since assignment: {source}, {sector}, {i+1}')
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
