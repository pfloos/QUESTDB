"""Prepare reviewed workbook energies for lazy loading in the explorer."""
import json
from collections import defaultdict
from molecular_data import workbook_measurement

TOLERANCE = 0.00051


def combined_value(items):
    """Retain an explicit source value or a complete two-component mean."""
    components = defaultdict(list)
    for item in items:
        components[item.get('component')].append(item)
    selected = {}
    for component, values in components.items():
        if max(v['value'] for v in values) - min(v['value'] for v in values) >= TOLERANCE:
            return None
        selected[component] = values[0]
    if None in selected and len(selected) != 1:
        return None
    if None in selected:
        return dict(energy=selected[None]['value'], source=selected[None]['source'])
    if set(selected) == {'1', '2'}:
        return dict(energy=(selected['1']['value'] + selected['2']['value']) / 2,
                    source=[selected['1']['source'], selected['2']['source']],
                    derivation='Arithmetic mean of source components 1 and 2')
    return None


def write_calculations(assets, collections):
    files = []
    conflicts = []
    counts = defaultdict(int)
    for group, rows in collections.items():
        output = {}
        for transition in rows:
            state_id = transition['id']
            preferred = {}
            verified_aliases = {}
            candidates = defaultdict(list)
            multireference = []
            for item in transition['results'] + transition['references']:
                locators = [item['source'], *item.get('additional_sources', [])]
                if 'multireference_source' in item:
                    locators.append(item['multireference_source'])
                seen = set()
                for src in locators:
                    if '/cas/docx/' not in src.get('path', '') or not all(k in src for k in ('table','row','column')):
                        continue
                    key = (src['path'],src['table'],src['row'],src['column'],src.get('source_variant',1))
                    if key in seen:
                        continue
                    seen.add(key)
                    multireference.append(dict(method=item['method'],basis=item['basis'],energy=item['value'],
                                               source=src,settings=item.get('settings',{}),
                                               relationship=item.get('source_relationship','curated_value_corroborated')))
                if item.get('multireference_variant'):
                    continue
                if not workbook_measurement(item):
                    preferred[item['method'], item['basis']] = item['value']
                    source = item.get('multireference_source', item['source'])
                    if item['method'] == 'PC-NEVPT2' and source['path'] == 'data/cas/docx/cucl_mrpt.docx':
                        verified_aliases['NEVPT2', item['basis']] = item['value']
                    continue
                if not item['basis']:
                    continue
                settings = json.dumps(item.get('settings', {}), sort_keys=True)
                candidates[item['method'], item['basis'], settings].append(item)
            calculations, references = [], []
            for (method, basis, settings_text), items in candidates.items():
                merged = combined_value(items)
                settings = json.loads(settings_text)
                if merged is None:
                    conflicts.append(dict(state_id=state_id, collection=group, method=method,
                                          basis=basis, reason='Multiple source values or incomplete component pair',
                                          measurements=items))
                    continue
                if not settings and (method, basis) in preferred:
                    if abs(merged['energy'] - preferred[method, basis]) >= TOLERANCE:
                        conflicts.append(dict(state_id=state_id, collection=group, method=method,
                                              basis=basis, reason='Workbook value differs from curated value',
                                              curated=preferred[method, basis], measurements=items))
                    continue
                alias = verified_aliases.get((method, basis))
                if not settings and alias is not None and abs(merged['energy'] - alias) < TOLERANCE:
                    continue
                label = method
                if 'frozen_core_orbitals' in settings:
                    label += f" [{settings['frozen_core_orbitals']} frozen core orbitals]"
                result = dict(method=label, basis=basis, **merged)
                if settings:
                    result['settings'] = settings
                target = references if method == 'TBE' else calculations
                target.append(result)
            if calculations or references or multireference:
                output[state_id] = dict(calculations=calculations, references=references)
                if multireference:
                    output[state_id]['multireference'] = multireference
                    counts['multireference'] += len(multireference)
                counts['states'] += 1
                counts['calculations'] += len(calculations)
                counts['references'] += len(references)
        if output:
            files.append(group)
            (assets / 'v2' / f'{group}-calculations.json').write_text(json.dumps(output, ensure_ascii=False))
    (assets / 'workbook-energy-conflicts.json').write_text(json.dumps(conflicts, ensure_ascii=False, indent=2))
    counts['conflicts'] = len(conflicts)
    return dict(calculation_files=files, calculation_counts=dict(counts))
