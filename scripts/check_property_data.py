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
    properties_2021_geometries = load('properties-2021-geometries')['geometries']
    if len(properties_2021_geometries) != 18:
        raise ValueError('Incomplete 2021 source geometries')
    for group in [list(geometries.values()), fci_geometries, properties_2021_geometries]:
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
    # Independent primary table counts, source frames and orbital-response/gauge identities.
    geometry_ids = {g['id'] for g in properties_2021_geometries}
    for scope, rows, measurements in [('ground-dipoles', 16, 568), ('excited-dipoles', 40, 1440), ('strengths', 34, 1224)]:
        dataset = load('properties-2021-' + scope)
        records = dataset['records']
        if len(records) != rows or sum(len(record['results']) for record in records) != measurements:
            raise ValueError('Incomplete 2021 primary table import')
        for record in records:
            if record['geometry_id'] not in geometry_ids:
                raise ValueError('Missing source dipole coordinate frame')
            keys = set()
            for result in record['results']:
                key = (result['observable'], result['method'], result['basis'], result.get('gauge'),
                       result.get('settings', {}).get('orbital_response'))
                if key in keys or result['basis'] != 'aug-cc-pVTZ':
                    raise ValueError('Merged distinct gauges or orbital response settings')
                keys.add(key)
                if 'original_source_value' in result and result['value'] != abs(result['original_source_value']):
                    raise ValueError('Incorrect derived dipole magnitude')
    # Table S17's reported MSE is reproduced with norms, its MAE with source components.
    # Keep both observations explicit, rather than silently mixing definitions online.
    for method, response, published_mse, published_mae in [('LR-CCSD', 'relaxed', -.010, .137),
            ('ISR-ADC(3/2)', None, .030, .189), ('TDDFT/B3LYP', None, .624, .780)]:
        signed_errors, norm_errors = [], []
        for record in load('properties-2021-excited-dipoles')['records']:
            raw = [result for result in record['results'] if result['observable'] == 'dipole_moment']
            reference = next(result['value'] for result in raw if result['method'] == 'TBE')
            value = next(result['value'] for result in raw if result['method'] == method
                         and result.get('settings', {}).get('orbital_response') == response)
            signed_errors.append(value - reference)
            norm_errors.append(abs(value) - abs(reference))
        if round(mean(norm_errors), 3) != published_mse or round(mean(map(abs, signed_errors)), 3) != published_mae:
            raise ValueError('Dipole transcription no longer reproduces source Table S17 conventions')
    # Table S13, independently reported length-gauge statistics across all 34 strengths.
    for method, mse, mae in [('LR-CC3', .002, .004), ('LR-CCSD', .005, .008), ('ISR-ADC(3/2)', .003, .015)]:
        errors = []
        for record in load('properties-2021-strengths')['records']:
            reference = next(result['value'] for result in record['results'] if result['method'] == 'TBE')
            value = next(result['value'] for result in record['results'] if result['method'] == method and result.get('gauge') == 'length')
            errors.append(value-reference)
        if round(mean(errors),3) != mse or round(mean(map(abs, errors)),3) != mae:
            raise ValueError('Oscillator-strength transcription differs from source Table S13')
    print('Validated primary ESA/FCI/2021 properties, 59 source geometries, orbital/gauge settings and published checks.')


def check_chrayteh_supplement():
    archive = load('chrayteh-2021-supplement')
    geometry_by_id = {geometry['id']: geometry for geometry in archive['geometries']}
    if len(archive['geometries']) != 22 or len(geometry_by_id) != 22:
        raise ValueError('Incomplete Chrayteh coordinate coverage')
    source_geometries = {geometry['id']: geometry
                         for name in ('properties-2021-geometries', 'esa-geometries')
                         for geometry in load(name)['geometries']}
    linked = [geometry for geometry in geometry_by_id.values() if 'equivalent_geometry_id' in geometry]
    if len(linked) != 15:
        raise ValueError('Unexpected Chrayteh geometry overlap')
    for geometry in linked:
        other = source_geometries[geometry['equivalent_geometry_id']]
        if (geometry['atoms'] != other['atoms'] or geometry['coordinate_unit'] != other['coordinate_unit']
                or geometry['canonical_geometry_id'] != other['canonical_geometry_id']):
            raise ValueError('Chrayteh geometry cross-reference changed')

    expected = ((24, 5, 120), (3, 8, 24), (16, 1, 16), (16, 9, 144),
                (15, 5, 74), (15, 5, 75), (15, 1, 15))
    for number, (table, (rows, columns, populated)) in enumerate(zip(archive['tables'], expected, strict=True), 1):
        if (table['table'], table['pdf_page'], len(table['rows']), len(table['columns'])) != (
                f'S{number}', number + 1, rows, columns):
            raise ValueError('Incomplete Chrayteh table coverage')
        values = [value for row in table['rows']
                  for value, _ in zip(row['values'], table['columns'], strict=True) if value is not None]
        if len(values) != populated or not all(math.isfinite(float(value)) for value in values):
            raise ValueError('Incomplete Chrayteh numeric transcription')
        if number >= 2:
            for column in table['columns']:
                geometry = geometry_by_id[column['geometry_id']]
                if geometry['molecule'] != table['molecule'] or (number >= 3 and geometry['geometry_label'] == 'GS'):
                    raise ValueError('Incorrect geometry for Chrayteh property')

    strengths = {record['id']: record for record in load('properties-2021-strengths')['records']}
    table = archive['tables'][0]
    equal = different = 0
    unresolved = []
    for row in table['rows']:
        geometry = geometry_by_id[row['geometry_id']]
        if geometry['molecule'] != row['molecule'] or geometry['geometry_label'] != 'GS':
            raise ValueError('Incorrect Chrayteh S1 geometry')
        if 'sarkar_strength_record_id' not in row:
            unresolved.append((row['molecule'], row['symmetry']))
            continue
        record = strengths[row['sarkar_strength_record_id']]
        if (record['geometry_id'] != geometry['equivalent_geometry_id'] or
                record['source_state_label'] != row['symmetry'] or
                record['source_symmetry_occurrence'] != row['source_symmetry_occurrence']):
            raise ValueError('Incorrect Chrayteh S1 state link')
        for value, column in zip(row['values'], table['columns'], strict=True):
            reference, = [result for result in record['results']
                          if result['method'] == column['method'] and result['basis'] == table['basis']
                          and result.get('gauge') == table['gauge'] and result['source']['table'] in ('S10', 'S11')]
            equal += value == reference['printed_value']
            different += value != reference['printed_value']
    if (equal, different, unresolved) != (107, 8, [('Thioformaldehyde', 'B2')]):
        raise ValueError('Chrayteh S1 reconciliation changed')


if __name__ == '__main__':
    main()
    check_chrayteh_supplement()
