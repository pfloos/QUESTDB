"""Reconstruct the published S8–S10 two-photon comparison from source cells."""

import json
from pathlib import Path
from statistics import correlation, mean, stdev
from math import sqrt


ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('all_singly_excited', 'Ryd', 'Val')
SOURCE_TABLES = {
    'S8': ('Q-CCSD', 'E-CCSD'),
    'S9': ('Q-CC2', 'I-ADC2'),
    'S10': ('B3LYP', 'BH&HLYP', 'CAM-B3LYP', 'LC-BLYP47', 'LC-BLYP33'),
}
SOURCES = {'S8': 'S5', 'S9': 'S5', 'S10': 'S7'}
ETHYLENE = ('Ethylene', '1B2g')
PYRROLE = ('Pyrrole', '1B1')


def state_key(row):
    return row['molecule'], row['state'].replace('′′', '″')


def cell_locator(table, row, column):
    return [table, row['table_row'], column + 1]


def value(cell):
    return float(cell if isinstance(cell, str) else cell['printed_value'])


def allocate(tables):
    refs = {}
    for number in (2, 4):
        table = tables[number]
        column = next(i for i, c in enumerate(table['columns'])
                      if c['observable'] == 'strength' and c['basis'] == 'aug-cc-pVDZ')
        for row in table['rows']:
            refs[state_key(row)] = (row, column, number)
    return refs


def build_pairs(tables, refs, state_sums, table_name, method, reconstructed):
    table = tables[table_name]
    column = next(i for i, c in enumerate(table['columns'])
                  if c['method'] == method and c['observable'] == 'strength')
    pairs = []
    exclusions = []
    grouped_rows = set()

    def pair(method_rows, reference_keys, character, rule):
        references = [refs[key] for key in reference_keys]
        return {
            'molecule': method_rows[0]['molecule'],
            'states': [r['state'] for r, _, _ in references],
            'character': character,
            'method_cells': [cell_locator(table_name, row, column) for row in method_rows],
            'reference_cells': [cell_locator(number, row, index) for row, index, number in references],
            'value': round(sum(value(row['values'][column]) for row in method_rows), 8),
            'reference': round(sum(value(row['values'][index]) for row, index, _ in references), 8),
            'rule': rule,
        }

    for group in state_sums:
        if group['table'] != table_name or column + 1 not in group['strength_value_columns']:
            continue
        members = [table['rows'][member['table_row'] - 1] for member in group['members']]
        grouped_rows.update(row['table_row'] for row in members)
        # Both published subgroup assignments follow from the S8/S9 row counts.
        character = {'Pyridine': 'Ryd', 'Pyrimidine': 'Val'}[group['molecule']] if reconstructed else 'Mixed'
        pairs.append(pair(members, [state_key(row) for row in members], character, 'source_marked_sum'))

    for row in table['rows']:
        if row['table_row'] in grouped_rows:
            continue
        key = state_key(row)
        reference_key = ('Ethylene', '1B1g') if reconstructed and key == ETHYLENE else key
        reference = refs.get(reference_key)
        cell = row['values'][column]
        flags = cell.get('flags', ()) if isinstance(cell, dict) else ()
        reason = None
        if reference is None:
            reason = 'unresolved_state_assignment'
        elif value(reference[0]['values'][0]) < 80:
            reason = 'singles_weight_below_80_percent'
        elif flags:
            reason = flags[0]
        elif isinstance(cell, dict) and cell.get('status') == 'divergent':
            reason = 'divergent'
        elif not reconstructed and value(reference[0]['values'][reference[1]]) < 3:
            reason = 'reference_strength_below_3_au'

        if reason:
            exclusions.append({'molecule': row['molecule'], 'state': row['state'],
                               'method_cell': cell_locator(table_name, row, column), 'reason': reason})
            continue

        reference_keys = [reference_key]
        rule = 'same_source_state_label'
        if key == ETHYLENE:
            rule = 'inferred_ethylene_label_equivalence'
        elif reconstructed and table_name == 'S7' and key == PYRROLE:
            reference_keys.append(('Pyrrole', '2B1'))
            rule = 'inferred_pyrrole_reference_sum'
        elif value(reference[0]['values'][reference[1]]) < 3:
            rule = 'published_membership_below_stated_threshold'
        character = reference[0]['character'].split()[0]
        pairs.append(pair([row], reference_keys, character, rule))
    return pairs, exclusions


def metrics(rows):
    differences = [row['value'] - row['reference'] for row in rows]
    return {
        'n': len(rows),
        'MAPE': 100 * mean(abs(delta) / row['reference'] for row, delta in zip(rows, differences, strict=True)),
        'MSE': mean(differences),
        'MAE': mean(map(abs, differences)),
        'RMSD': sqrt(mean(delta ** 2 for delta in differences)),
        'MAX+': max(differences),
        'MAX−': -min(differences),
        'SDE': stdev(differences),
        'R2': correlation([r['reference'] for r in rows], [r['value'] for r in rows]) ** 2,
    }


def summarize(rows):
    return {group: {key: round(value, 6) for key, value in metrics(
        [row for row in rows if group == 'all_singly_excited' or row['character'] == group]).items()}
            for group in GROUPS}


def audit(source, printed):
    tables = {table['table']: table for table in source['tables']}
    references = allocate(tables)
    methods = {}
    for stats_table, names in SOURCE_TABLES.items():
        for index, method in enumerate(names):
            reconstructed, excluded = build_pairs(tables, references, source['state_sums'],
                                                  SOURCES[stats_table], method, True)
            conservative, conservative_exclusions = build_pairs(tables, references, source['state_sums'],
                                                               SOURCES[stats_table], method, False)
            source_columns = printed[stats_table]['columns']
            published = {group: {key: values[group_index * len(names) + index] for key, values in source_columns.items()}
                         for group_index, group in enumerate(GROUPS)}
            result = summarize(reconstructed)
            for group in GROUPS:
                if int(published[group]['n']) != result[group]['n']:
                    raise ValueError(f'Could not reconstruct the published sample size for {method} {group}')
                if abs(float(published[group]['MAE']) - result[group]['MAE']) > 0.06:
                    raise ValueError(f'Unexpected published MAE mismatch for {method} {group}')
                if abs(float(published[group]['MAPE']) - result[group]['MAPE']) > 0.25:
                    raise ValueError(f'Unexpected published MAPE mismatch for {method} {group}')
                for computed, printed_heading in (('MAX+', 'MAX−'), ('MAX−', 'MAX+')):
                    if abs(float(published[group][printed_heading]) - result[group][computed]) > 0.11:
                        raise ValueError(f'Unexpected published error extremum for {method} {group}')
            methods[method] = {
                'published_table': stats_table, 'published_metrics': published,
                'reconstructed_metrics': result, 'conservative_metrics': summarize(conservative),
                'reconstructed_pairs': reconstructed, 'reconstructed_exclusions': excluded,
                'conservative_exclusions': conservative_exclusions,
            }
    return {
        'schema_version': 1,
        'source': 'data/properties/naim-2024-two-photon.json',
        'correction_doi': source['correction_doi'],
        'comparison_basis': 'aug-cc-pVDZ',
        'method_minus_reference': True,
        'deviation_estimator': 'sample_standard_deviation',
        'methods': methods,
    }


if __name__ == '__main__':
    source = json.loads((ROOT / 'data/properties/naim-2024-two-photon.json').read_text(encoding='utf-8'))
    printed = json.loads((ROOT / 'data/audits/naim-two-photon-published-statistics.json').read_text(encoding='utf-8'))
    print(json.dumps(audit(source, printed), ensure_ascii=False, indent=2))
