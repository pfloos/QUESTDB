"""Check charged-target metadata and method settings in the built molecular archive."""
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from charged_metadata import core_targets
from molecular_v3 import to_v2


def main():
    site = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'site'
    core_states, valence_states = set(), set()
    exchange, flows = Counter(), Counter()
    known_core = core_targets(ROOT)
    with ZipFile(site / 'data/v3/QUESTDB-v3.zip') as archive:
        for name in archive.namelist():
            if not name.startswith(('core_IPs/', 'valence_IPs/')):
                continue
            molecule = to_v2(json.loads(archive.read(name)))
            states = {state['id']: state for state in molecule['states'][1:]}
            if name.startswith('core_IPs/'):
                core_states.update(states)
                for state in states.values():
                    if state['ionization'] != known_core[Path(state['source']['path']).stem]:
                        raise ValueError('Missing ionized element/shell')
            else:
                valence_states.update(states)
                if any(not state.get('configuration') or state.get('multiplicity') != 2 for state in states.values()):
                    raise ValueError('Missing valence-state descriptions')
            for transition in molecule['transitions']:
                state = states[transition['final_state_id']]
                if name.startswith('valence_IPs/'):
                    expected = 'satellite_ionization' if state['source']['sector'] == 'Satellite' else 'valence_ionization'
                    if transition['process'] != expected:
                        raise ValueError('Satellite and one-hole sectors were merged')
                else:
                    for result in transition['results']:
                        settings = result.get('settings', {})
                        if result['method'] == 'G0W0@PBEh':
                            fraction = .70 if state['ionization']['element'] in {'Si','P','S','Cl'} else .45
                            if settings.get('exact_exchange_fraction') != fraction or settings.get('eta_hartree') != 0:
                                raise ValueError('Incorrect core-IP PBEh settings')
                            exchange[fraction] += 1
                        if result['method'] in {'evGF2@HF','qsGF2'}:
                            if settings.get('srg_flow_parameter') != 1:
                                raise ValueError('GF2 core-IP flow parameter must be 1')
                            flows[result['method']] += 1
    if len(core_states) != 84 or len(valence_states) != 100 or exchange != {.45:73, .70:11} or flows != {'evGF2@HF':84, 'qsGF2':84}:
        raise ValueError('Incomplete charged descriptions or method settings')
    print('Validated 184 charged-state descriptions, PBEh fractions and both GF2 s=1 sets.')


if __name__ == '__main__':
    main()
