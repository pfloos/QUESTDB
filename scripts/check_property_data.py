"""Check source property units, geometry scope, and reference transcription."""
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from molecular_data import read_molecule
from validation import property_dataset_entries


def load(name):
    return json.loads((ROOT / 'data/properties' / (name + '.json')).read_text())


def check_reference_construction(geometry_ids):
    scopes = ('ground-dipoles', 'excited-dipoles', 'strengths', 'excitation-energies')
    datasets = {f'properties-2021-{scope}': {
        record['id']: record for record in load(f'properties-2021-{scope}')['records']
    } for scope in scopes}
    energies = datasets['properties-2021-excitation-energies']
    if len(energies) != 46 or len({record['molecule'] for record in energies.values()}) != 18:
        raise ValueError('Incomplete Table S6 state coverage')
    for number, record in enumerate(energies.values(), 1):
        results = record['results']
        if (len(results) != 12 or len({result['method'] for result in results}) != 12
                or record['geometry_id'] not in geometry_ids):
            raise ValueError('Incomplete S6 method or geometry coverage')
        for column, value in enumerate(results, 1):
            expected = dict(table='S6', pdf_page=13, table_row=number, value_column=column)
            if (value['source'] != expected or value['basis'] != 'aug-cc-pVTZ'
                    or value['unit'] != 'eV' or value['observable'] != 'energy'
                    or value['value'] != float(value['printed_value'])):
                raise ValueError('Invalid Table S6 value or provenance')
    checks = {'properties2021-energy-s6-01': '6.410', 'properties2021-energy-s6-15': '8.037',
              'properties2021-energy-s6-46': '9.966'}
    for identifier, printed in checks.items():
        if next(r['printed_value'] for r in energies[identifier]['results'] if r['method'] == 'CC3') != printed:
            raise ValueError(f'Unexpected CC3 anchor for {identifier}')

    study = load('properties-2021-reference-construction')
    counts = dict(same_as=0, compare_with=0, numeric=0, cbs=0)
    caspt2_counts = {}
    for table, expected_rows in zip(study['tables'], (14, 11, 9, 16, 16), strict=True):
        if len(table['rows']) != expected_rows or table['geometry_id'] not in geometry_ids:
            raise ValueError('Incomplete reference-construction table')
        caspt2 = [row for row in table['rows'] if row['method'].startswith('CASPT2')]
        if caspt2:
            count = check_caspt2_construction(table, caspt2)
            caspt2_counts[table['table']] = count
        for row in table['rows']:
            if row['method'].startswith('CASPT2'):
                continue
            for column, cell in zip(table['columns'], row['cells'], strict=True):
                if cell is None:
                    continue
                if isinstance(cell, str):
                    kind = 'cbs' if row['basis'] == 'CBS' else 'numeric'
                    numbers = cell.split('±')
                    if len(numbers) != (2 if kind == 'cbs' else 1) or not all(math.isfinite(float(v)) for v in numbers):
                        raise ValueError('Invalid printed value in reference construction')
                    counts[kind] += 1
                    continue
                kind = 'same_as' if 'same_as' in cell else 'compare_with'
                counts[kind] += 1
                link = cell[kind]
                record = datasets[link['dataset']][link['record_id']]
                if (record['geometry_id'] != table['geometry_id'] or record['source_state_label'] != column['state']
                        or record['source_symmetry_occurrence'] != column['occurrence']):
                    raise ValueError('Reference-construction link points to a different property state')
                options = [r for r in record['results'] if r['observable'] == column['observable']
                           and r['source']['table'] == link['table'] and r['source']['value_column'] == link['value_column']]
                if len(options) != 1 or options[0]['basis'] != row['basis'] or options[0]['unit'] != column['unit']:
                    raise ValueError('Reference-construction link does not resolve uniquely')
                if kind == 'compare_with' and float(cell['printed_value']) == options[0]['value']:
                    raise ValueError('An exact repeat was classified as a source difference')
    if counts != dict(same_as=126, compare_with=3, numeric=314, cbs=10):
        raise ValueError(f'Unexpected reference-construction coverage: {counts}')
    if caspt2_counts != {'S2': 10, 'S4': 14, 'S5': 14}:
        raise ValueError(f'Unexpected CASPT2 coverage: {caspt2_counts}')


def check_caspt2_construction(table, rows):
    if len(rows) != 2 or [r['method'] for r in rows] != ['CASPT2', 'CASPT2 (No IPEA)']:
        raise ValueError('Expected both CASPT2 IPEA variants')
    total = 0
    footnotes = table['caspt2_active_space_footnotes']
    for row, shift in zip(rows, (0.25, 0.0), strict=True):
        if (row['basis'] != 'aug-cc-pVTZ' or row['settings'] != {
                'ipea_shift_hartree': shift, 'level_shift_hartree': 0.3, 'orbital_response': None}):
            raise ValueError('Invalid CASPT2 settings')
        for column, cell, marker in zip(table['columns'], row['cells'], row['cell_footnotes'], strict=True):
            if cell is None:
                if marker is not None:
                    raise ValueError('Footnote on a missing CASPT2 cell')
                continue
            if (marker not in footnotes or column['observable'] not in ('energy', 'dipole_moment')
                    or not math.isfinite(float(cell))):
                raise ValueError('Invalid CASPT2 value or source footnote')
            space = footnotes[marker]
            if not (0 < space['active_electrons'] <= 2 * space['active_orbitals']):
                raise ValueError('Invalid CASPT2 active space')
            if column['state'] != 'GS' and column['state'] not in {
                    state['symmetry'] for state in space['state_average']}:
                if (table['table'], marker, column['state'], space.get('review_status')) != (
                        'S5', 'e', 'A2', 'source_symmetry_conflict'):
                    raise ValueError('Unreviewed CASPT2 state-average conflict')
            total += 1
    return total


def check_s20_water_review():
    water = load('properties-2021-water-s19-s22')
    table = next(t for t in water['tables'] if t['source']['table'] == 'S20')
    review = table['review']
    basis = review['basis']
    index = table['basis'].index(basis)
    references = {r['state']: r for r in table['rows'] if r['method'] == review['reference_method']}
    if {state: row['values'][index] for state, row in references.items()} != review['reference_values']:
        raise ValueError('Table S20 review does not match the printed references')
    if any(basis not in r.get('excluded_basis', []) for r in references.values()):
        raise ValueError('Disputed S20 references must stay outside the benchmark')
    for method, expected in review['relative_mean_error_percent']['published'].items():
        rows = [r for r in table['rows'] if r['method'] == method]
        if {r['state'] for r in rows} != references.keys():
            raise ValueError('Incomplete S20 comparison')
        error = mean(100 * (float(r['values'][index]) / float(references[r['state']]['values'][index]) - 1)
                     for r in rows)
        if round(error) != expected:
            raise ValueError(f'S20 calculation no longer reproduces the prose for {method}')


def check_software_comparisons():
    archive = load('properties-2021-software-comparisons')
    expected = (('S8', 16, 16, 16, 241, 0), ('S16', 27, 40, 14, 441, 6))
    for table, (label, page, rows, columns, exact, blanks) in zip(archive['tables'], expected, strict=True):
        if (table['table'], table['pdf_page'], len(table['rows']), len(table['columns'])) != (
                label, page, rows, columns):
            raise ValueError(f'Incomplete software comparison {label}')
        primary = load(table['primary_dataset'].removesuffix('.json'))['records']
        matches = missing = 0
        for row, record in zip(table['rows'], primary, strict=True):
            if row['primary_record_id'] != record['id'] or row['geometry_id'] != record['geometry_id']:
                raise ValueError(f'Invalid primary record link for {label}')
            for cell, column in zip(row['values'], table['columns'], strict=True):
                if cell is None:
                    missing += 1
                    continue
                method, _, response = column['method'].partition('/')
                orbital_response = {'OR': 'relaxed', 'OU': 'unrelaxed', '': None}[response]
                candidates = [result for result in record['results']
                              if result['method'] == method and result['basis'] == table['basis']
                              and result['unit'] == table['unit'] and result['observable'] == 'dipole_moment'
                              and result.get('settings', {}).get('orbital_response') == orbital_response]
                if len(candidates) != 1 or not math.isfinite(float(cell)):
                    raise ValueError(f'Invalid software comparison datum in {label}')
                matches += cell == candidates[0]['printed_value']
        if (matches, missing) != (exact, blanks):
            raise ValueError(f'Unexpected exact matches or blanks in {label}')


def check_property_crosswalk():
    """Check the reviewed source rows and their canonical link destinations."""
    crosswalk = json.loads((ROOT / 'data/audits/property-state-crosswalk.json').read_text())
    records = crosswalk['records']
    datasets = {}
    for name in crosswalk['counts']:
        data = load(name)
        entries = property_dataset_entries(data)
        datasets[name] = {entry['id']: entry for entry in entries}
    molecules = {}
    counts = {name: {'matched': 0, 'unresolved': 0} for name in datasets}
    seen = set()
    for entry in records:
        dataset, identifier = entry['dataset'], entry['record_id']
        key = (dataset, identifier)
        if key in seen or identifier not in datasets[dataset]:
            raise ValueError(f'Invalid or repeated crosswalk source: {key}')
        seen.add(key)
        status = entry['status']
        counts[dataset][status] += 1
        if status == 'unresolved':
            if not entry['reason']:
                raise ValueError(f'Missing crosswalk review reason: {key}')
            continue
        file = entry['molecule_file']
        if file not in molecules:
            molecules[file] = read_molecule(ROOT / file)
        molecule = molecules[file]
        target, = (item for item in molecule[entry['target_kind']] if item['id'] == entry['target_id'])
        link = dict(path=f'data/properties/{dataset}.json', record_id=identifier,
                    geometry_id=entry['geometry_id'])
        if target.get('property_records', []).count(link) != 1:
            raise ValueError(f'Missing or repeated canonical source link: {key}')
        if 'energy_matches' in entry:
            source = datasets[dataset][identifier]
            matches = entry['energy_matches']
            if len({m['method'] for m in matches if m['method'] != 'TBE'}) < 2 or (
                    dataset != 'fci-2023' and not any(m['method'] == 'CC3' for m in matches)):
                raise ValueError(f'Insufficient energy corroboration: {key}')
            for match in matches:
                method, basis = match['method'], match['basis']
                source_values = [r['value'] for r in source['results']
                                 if r['observable'] == 'energy' and r['basis'] == basis
                                 and r['method'].removeprefix('LR-') == method]
                target_values = [r['value'] for r in target['references'] + target['results']
                                 if r['observable'] == 'energy' and r['basis'] == basis
                                 and r['method'] == method]
                if (match['source'] not in source_values or match['quest'] not in target_values
                        or abs(match['source'] - match['quest']) > 0.00100001):
                    raise ValueError(f'Outdated energy corroboration: {key}')
    expected = {(name, identifier) for name, entries in datasets.items() for identifier in entries}
    if seen != expected or counts != crosswalk['counts']:
        raise ValueError('Incomplete property crosswalk coverage')
    expected_links = {(entry['dataset'], entry['record_id']) for entry in records if entry['status'] == 'matched'}
    actual_links = []
    for molecule in molecules.values():
        for target in molecule['states'] + molecule['transitions']:
            for link in target.get('property_records', []):
                dataset = Path(link['path']).stem
                if dataset in datasets:
                    actual_links.append((dataset, link['record_id']))
    if len(actual_links) != len(set(actual_links)) or set(actual_links) != expected_links:
        raise ValueError('Repeated or unreviewed source links in the property crosswalk')



def check_esa_pair_crosswalk():
    ledger = json.loads((ROOT / 'data/audits/property-esa-pair-crosswalk.json').read_text())
    crosswalk = json.loads((ROOT / 'data/audits/property-state-crosswalk.json').read_text())
    reviewed = {e['record_id']: e for e in crosswalk['records']
                if e['dataset'] == 'esa-ground-absorption' and e['status'] == 'matched'}
    absorption = {t['id']:t for t in load('esa-ground-absorption')['transitions']}
    seen = set()
    for entry in ledger['records']:
        ds = entry['dataset']
        key = (ds, entry['record_id'])
        assert key not in seen
        seen.add(key)
        target, = [t for t in load(ds)['transitions'] if t['id']==entry['record_id']]
        assert target['geometry_id'] == entry['source_geometry_id']
        for side in ('initial', 'final'):
            item = entry[side]
            if item is None: continue
            source = absorption[item['absorption_record_id']]
            link = reviewed[source['id']]
            assert source['geometry_id'] == target['geometry_id']
            assert source['final_state_id'] == target[side+'_state_id']
            assert link['molecule_file'] == item['molecule_file'] and link['geometry_id'] == item['geometry_id']
            mol = read_molecule(ROOT / item['molecule_file'])
            transition, = [t for t in mol['transitions'] if t['id'] == link['target_id']]
            assert transition['final_state_id'] == item['state_id']
        expected = 'matched' if entry['initial'] and entry['final'] else 'partial' if entry['initial'] or entry['final'] else 'unresolved'
        assert entry['status'] == expected
    expected = {(ds,t['id']) for ds in ('esa-ground-geometry','esa-relaxed-absorption','esa-relaxed-geometry')
                for t in load(ds)['transitions']}
    assert seen == expected
    print('Verified complete ESA pair crosswalk coverage.')


def main():
    check_esa_pair_crosswalk()
    check_software_comparisons()
    check_s20_water_review()
    check_property_crosswalk()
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
    check_reference_construction(geometry_ids)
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
