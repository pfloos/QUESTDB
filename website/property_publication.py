"""Publish reviewed oscillator strengths while retaining source-table provenance."""

import json
import shutil
from itertools import product

from molecular_data import AVTZ, read_json, workbook_measurement


def consolidate_main_strengths(items):
    """Coalesce equal legacy and workbook values on the same MAIN transition."""
    results = []
    legacy = []
    for item in items:
        if (item['observable'], item['method'], item['basis']) != ('oscillator_strength', 'LR-CC3', AVTZ):
            results.append(item)
            continue
        if not workbook_measurement(item):
            copy = dict(item)
            legacy.append(copy)
            results.append(copy)
            continue
        equal = [candidate for candidate in legacy if all(
            candidate.get(field) == item.get(field)
            for field in ('value', 'unit', 'gauge', 'settings', 'representation', 'component')
        )]
        if len(equal) == 1 and item['value'] is not None:
            prior = equal[0]
            prior['additional_sources'] = [*prior.get('additional_sources', []), item['source']]
        else:
            results.append(item)
    return results


def strength_key(result):
    return (result['method'], result['basis'], result.get('gauge'), result['unit'])


def finite_strengths(record):
    return {strength_key(result): result for result in record['results']
            if result['observable'] == 'oscillator_strength' and result['value'] is not None}


def add_water_basis_study(sarkar, table):
    water = {record['source_state_label']: record for record in sarkar['records']
             if record['molecule'] == 'Water'}
    existing = {state: finite_strengths(record) for state, record in water.items()}
    columns = list(product(table['basis'], table['gauge']))
    for row_number, row in enumerate(table['rows'], 1):
        state = row['state']
        expected = len(columns) - len(table['gauge']) if row['method'] == 'EOM-CCSD' else len(columns)
        if len(row['values']) != expected:
            raise ValueError(f'Unexpected water S18 column count on row {row_number}')
        for column, ((basis, gauge), printed) in enumerate(zip(columns, row['values']), 1):
            source = dict(table['source'], table_row=row_number, value_column=column)
            result = dict(method=row['method'], basis=basis, gauge=gauge, observable='oscillator_strength',
                          unit='1', value=float(printed), printed_value=printed, source=source)
            key = strength_key(result)
            previous = existing[state].get(key)
            if previous is None:
                water[state]['results'].append(result)
                existing[state][key] = result
            elif previous['value'] == result['value']:
                previous.setdefault('additional_sources', []).append(dict(source, printed_value=printed))
            else:
                raise ValueError(f'Water {state}: conflicting oscillator strengths for {key} in S18')


def review_ground_absorption(sarkar, sirucek, review):
    """Edit publication copies using matched states and verified selection rules."""
    references = {record['id']: record for record in sarkar['records']}
    absorptions = {record['id']: record for record in sirucek['transitions']}
    supplement = sirucek['source']['supplement_doi']
    for match in review['state_matches']:
        reference = references[match['sarkar_id']]
        absorption = absorptions[match['sirucek_id']]
        canonical = finite_strengths(reference)
        for key, result in finite_strengths(absorption).items():
            other = canonical.get(key)
            if other is None or other['value'] != result['value'] or other.get('settings') != result.get('settings'):
                continue
            other.setdefault('additional_sources', []).append(dict(result['source'], supplement_doi=supplement,
                                                                  printed_value=result.get('printed_value')))
            absorption['results'].remove(result)

    for transition_id in review['forbidden_zero_transition_ids']:
        absorption = absorptions[transition_id]
        absorption['results'] = [result for result in absorption['results']
                                 if not (result['observable'] == 'oscillator_strength' and result['value'] == 0)]


def publish_property_datasets(root, target):
    property_directory = root / 'data/properties'
    sarkar_path = property_directory / 'properties-2021-strengths.json'
    sirucek_path = property_directory / 'esa-ground-absorption.json'
    water_path = property_directory / 'properties-2021-water-s18.json'
    sarkar, sirucek = read_json(sarkar_path), read_json(sirucek_path)
    add_water_basis_study(sarkar, read_json(water_path))
    review = read_json(root / 'data/audits/one-photon-review.json')
    review_ground_absorption(sarkar, sirucek, review)
    for path in property_directory.glob('*.json'):
        if path not in (sarkar_path, sirucek_path, water_path):
            shutil.copyfile(path, target / path.name)
    for path, data in ((sarkar_path, sarkar), (sirucek_path, sirucek)):
        (target / path.name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                                       encoding='utf-8')
