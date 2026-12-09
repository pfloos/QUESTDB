"""Check source property units, geometry scope, and reference transcription."""
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / 'data/properties' / (name + '.json')).read_text())


def main():
    geometries = {g['id']: g for g in load('esa-geometries')['geometries']}
    for scope, expected in [('ground-absorption', 71), ('ground-geometry', 53),
                            ('relaxed-absorption', 16), ('relaxed-geometry', 14)]:
        data = load('esa-' + scope)
        if len(data['transitions']) != expected:
            raise ValueError(f'Incomplete ESA scope {scope}')
        seen = set()
        for transition in data['transitions']:
            if transition['id'] in seen or transition['geometry_id'] not in geometries:
                raise ValueError(f'Invalid ESA identity or geometry in {scope}')
            seen.add(transition['id'])
            if scope.startswith('relaxed') and transition['geometry_label'] not in {'S1', 'S2'}:
                raise ValueError('Relaxed geometry data were mixed with S0 data')
            for result in transition['results']:
                if not result['method'] or not result['basis'] or not result['source']['table']:
                    raise ValueError('Incomplete ESA provenance')
                if result['value'] is not None and not math.isfinite(result['value']):
                    raise ValueError('Nonfinite property value')
    # Verify original coordinate frames, source-to-canonical equivalence and GS defaults.
    import sys
    sys.path.insert(0, str(ROOT / 'website'))
    from geometry_matching import annotate_geometries
    registry = json.loads((ROOT / 'geometries/registry.json').read_text())['geometries']
    fci_geometries = load('fci-geometries')['geometries']
    if len(fci_geometries) != 11 or sum(len(g['hf_energies']) for g in fci_geometries) != 34:
        raise ValueError('Incomplete original FCI coordinates or HF energies')
    for group in [list(geometries.values()), fci_geometries]:
        expected = [(g.get('canonical_geometry_id'), g.get('molecule_id')) for g in group]
        if any(identifier is None or species is None for identifier, species in expected):
            raise ValueError('Unverified property geometry link')
        annotate_geometries(ROOT, group)
        if expected != [(g.get('canonical_geometry_id'), g.get('molecule_id')) for g in group]:
            raise ValueError('Property geometry differs from canonical assignment')
    for species in ['carbon_monoxide', 'glyoxal', 'silylidene']:
        if registry[species].get('variant') != 'GS' or registry[species].get('default') is not True:
            raise ValueError('Original neutral ground-state geometry must stay the default')
    data = load('fci-2023')
    if len(data['molecules']) != 11 or sum(len(m['states']) for m in data['molecules']) != 26:
        raise ValueError('Incomplete FCI property state coverage')
    count = 0
    for molecule in data['molecules']:
        if not molecule.get('canonical_geometry_id') or not molecule.get('molecule_id'):
            raise ValueError('Missing canonical FCI molecule identity')
        states = {s['id'] for s in molecule['states']}
        for state in molecule['states']:
            for result in state['properties']:
                if result['observable'] != 'dipole_moment_magnitude' or result['unit'] != 'D' or result['value'] < 0:
                    raise ValueError('Incorrect dipole magnitude or unit')
                count += 1
        for transition in molecule['transitions']:
            if transition['initial_state_id'] not in states or transition['final_state_id'] not in states:
                raise ValueError('Orphan FCI transition')
    if count != 396:
        raise ValueError('Incomplete permanent dipole import')
    bh = next(m for m in data['molecules'] if m['molecule'] == 'BH')
    reference = next(r for r in bh['states'][0]['properties'] if r['method'] == 'exFCI' and r['basis'] == 'aug-cc-pVTZ')
    if reference['printed_value'] != '1.408(0)' or reference['error_estimate'] != 0:
        raise ValueError('FCI Table I reference transcription changed')
    # Independent rounded MSE/MAE from corrected ESA Table S44.
    for method, expected_mse, expected_mae in [('QR-CCSD', .005, .006), ('QR-CC2', .014, .020), ('ISR-ADC(2)', .018, .022)]:
        errors = []
        for transition in load('esa-ground-geometry')['transitions']:
            values = {r['method']: r['value'] for r in transition['results']
                      if r['observable'] == 'oscillator_strength' and r.get('gauge') == 'length'
                      and r['basis'] == 'd-aug-cc-pVTZ'}
            if method in values and 'QR-CC3' in values:
                errors.append(values[method] - values['QR-CC3'])
        if len(errors) != 53 or round(mean(errors), 3) != expected_mse or round(mean(map(abs, errors)), 3) != expected_mae:
            raise ValueError(f'ESA statistics disagree with corrected Table S44 for {method}')
    print('Validated all primary ESA scopes, 41 source geometry links, 34 HF energies, 396 dipoles, and published statistics.')


if __name__ == '__main__':
    main()
