"""Publish reviewed spectroscopic properties with source-table provenance."""

import json
import shutil
from itertools import product

from molecular_data import read_json, workbook_measurement
from property_table_views import (tpa_view, chrayteh_view, software_view,
                                  chrayteh_supplement_view, construction_view)


def measurement_fields(item):
    return {key: value for key, value in item.items()
            if key not in ('source', 'additional_sources', 'printed_value')}


def consolidate_property_sources(items):
    """Coalesce exact historical and workbook repeats on the same state or transition."""
    results = []
    legacy = []
    for item in items:
        if item['source'].get('path', '').startswith('data/json/'):
            copy = dict(item)
            legacy.append(copy)
            results.append(copy)
            continue
        if not workbook_measurement(item) or item['value'] is None:
            results.append(item)
            continue
        fields = measurement_fields(item)
        equal = [candidate for candidate in legacy if measurement_fields(candidate) == fields]
        if len(equal) == 1:
            prior = equal[0]
            citation = dict(item['source'])
            if 'printed_value' in item:
                citation['printed_value'] = item['printed_value']
            prior['additional_sources'] = [*prior.get('additional_sources', []), citation]
        else:
            results.append(item)
    return results


def strength_key(result):
    return (result['method'], result['basis'], result.get('gauge'), result['unit'])


def finite_strengths(record):
    return {strength_key(result): result for result in record['results']
            if result['observable'] == 'oscillator_strength' and result['value'] is not None}


def water_measurements(table):
    strength = 'gauge' in table
    labels = table['gauge'] if strength else table['orbital_response']
    columns = list(product(table['basis'], labels))
    for row_number, row in enumerate(table['rows'], 1):
        for column, ((basis, label), printed) in enumerate(zip(columns, row['values'], strict=True), 1):
            if printed is None or label == 'difference' or basis in row.get('excluded_basis', []):
                continue
            source = dict(table['source'], table_row=row_number, value_column=column)
            if 'source_method' in row:
                source['method_label'] = row['source_method']
            state = row['state']
            value = float(printed)
            result = dict(method=row['method'], basis=basis, value=value, printed_value=printed, source=source)
            if strength:
                yield state, dict(result, gauge=label, observable='oscillator_strength', unit='1')
            else:
                result.update(observable='dipole_moment', unit='D', representation='signed_component')
                response = row.get('orbital_response', label)
                if response:
                    result['settings'] = {'orbital_response': response}
                yield state, result
                yield state, dict(result, observable='dipole_moment_magnitude', value=abs(value),
                                  printed_value=f'{abs(value):.3f}', original_source_value=value,
                                  derivation='Absolute value of the signed source component')


def water_measurement_key(result):
    return (*strength_key(result), result['observable'], result.get('representation'),
            result.get('settings', {}).get('orbital_response'))


def add_water_basis_study(sarkar, table):
    water = {record['source_state_label']: record for record in sarkar['records']
             if record['molecule'] == 'Water'}
    existing = {state: {water_measurement_key(result): result for result in record['results']}
                for state, record in water.items()}
    for state, result in water_measurements(table):
        key = water_measurement_key(result)
        previous = existing[state].get(key)
        if previous is None:
            water[state]['results'].append(result)
            existing[state][key] = result
        else:
            entry = dict(result['source'], printed_value=result['printed_value'])
            if previous['value'] == result['value']:
                previous.setdefault('additional_sources', []).append(entry)
            else:
                previous.setdefault('reported_alternatives', []).append(dict(entry, value=result['value']))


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


def review_esa_basis_repeats(dataset):
    """S38 repeats QR-CC3 entries for one ESA record; preserve both source reports.

    Keep the original primary-table value in comparisons. Equal values share
    citations; the two discrepant printed alternatives remain visible. The raw
    source archive is not changed, and no statistical observation is duplicated.
    """
    record, = [r for r in dataset['transitions'] if r['id']=='esa-d2b7fc19d4470727']
    primary={}
    retained=[]
    doi=dataset['source']['supplement_doi']
    counts={'equal':0,'different':0}
    for result in record['results']:
        fields={k:v for k,v in result.items() if k not in ('source','additional_sources','reported_alternatives','printed_value','value')}
        key=json.dumps(fields,sort_keys=True,ensure_ascii=False)
        previous=primary.get(key)
        if result['source'].get('table')=='S38' and previous is not None:
            citation=dict(result['source'],supplement_doi=doi,printed_value=result.get('printed_value'))
            if result['value']==previous['value']:
                previous.setdefault('additional_sources',[]).append(citation)
                counts['equal']+=1
            else:
                previous.setdefault('reported_alternatives',[]).append(dict(citation,value=result['value']))
                counts['different']+=1
            continue
        retained.append(result)
        if previous is None:primary[key]=result
    if counts!={'equal':14,'different':2}:
        raise ValueError(f'Unexpected ESA S38 reconciliation: {counts}')
    record['results']=retained


def publish_property_datasets(root, target):
    property_directory = root / 'data/properties'
    sarkar_path = property_directory / 'properties-2021-strengths.json'
    sirucek_path = property_directory / 'esa-ground-absorption.json'
    esa_path = property_directory / 'esa-ground-geometry.json'
    water_path = property_directory / 'properties-2021-water-s18.json'
    dipoles_path = property_directory / 'properties-2021-excited-dipoles.json'
    extra_path = property_directory / 'properties-2021-water-s19-s22.json'
    sarkar, sirucek = read_json(sarkar_path), read_json(sirucek_path)
    dipoles = read_json(dipoles_path)
    add_water_basis_study(sarkar, read_json(water_path))
    for table in read_json(extra_path)['tables']:
        add_water_basis_study(sarkar if 'gauge' in table else dipoles, table)
    review = read_json(root / 'data/audits/one-photon-review.json')
    review_ground_absorption(sarkar, sirucek, review)
    esa=read_json(esa_path)
    review_esa_basis_repeats(esa)
    tpa_path = property_directory / 'naim-2024-two-photon.json'
    chrayteh_path = property_directory / 'chrayteh-2021-main.json'
    software_path = property_directory / 'properties-2021-software-comparisons.json'
    chrayteh_si_path = property_directory / 'chrayteh-2021-supplement.json'
    construction_path = property_directory / 'properties-2021-reference-construction.json'
    source_records = {name: {r["id"]:r for r in read_json(property_directory / (name + ".json"))["records"]}
                      for name in ("properties-2021-ground-dipoles","properties-2021-excited-dipoles",
                                   "properties-2021-excitation-energies","properties-2021-strengths")}
    published = {sarkar_path: sarkar, sirucek_path: sirucek, dipoles_path: dipoles, esa_path: esa,
                 tpa_path: tpa_view(read_json(tpa_path)), chrayteh_path: chrayteh_view(read_json(chrayteh_path)),
                 software_path: software_view(read_json(software_path)),
                 chrayteh_si_path: chrayteh_supplement_view(read_json(chrayteh_si_path)),
                 construction_path: construction_view(read_json(construction_path), source_records)}
    for path in property_directory.glob('*.json'):
        if path not in published and path != water_path:
            shutil.copyfile(path, target / path.name)
    for path, data in published.items():
        (target / path.name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                                       encoding='utf-8')
