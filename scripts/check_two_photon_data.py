"""Validate the Naim two-photon reference and corrected supplement archive."""

from collections import Counter
import json
from pathlib import Path


def main():
    path = Path(__file__).resolve().parents[1] / 'data/properties/naim-2024-two-photon.json'
    archive = json.loads(path.read_text(encoding='utf-8'))
    geometries = {item['id']: item['molecule'] for item in archive['geometries']}
    if len(archive['geometries']) != 25 or len(geometries) != 25:
        raise ValueError('Incomplete two-photon geometries')

    tables = {table['table']: table for table in archive['tables']}
    if {key: len(table['rows']) for key, table in tables.items()} != {
            1: 8, 2: 50, 4: 34, 'S3': 18, 'S4': 19, 'S5': 83, 'S6': 6, 'S7': 82}:
        raise ValueError('Incomplete two-photon table coverage')
    counts = Counter()
    for table in tables.values():
        for number, row in enumerate(table['rows'], 1):
            if row['table_row'] != number or geometries[row['geometry_id']] != row['molecule']:
                raise ValueError('Invalid two-photon source row or geometry')
            for column, cell in zip(table['columns'], row['values'], strict=True):
                counts['cells'] += 1
                if isinstance(cell, str):
                    continue
                counts.update(cell.get('flags', ()))
                if cell.get('status') == 'divergent':
                    counts['divergent'] += 1
                if 'same_as' in cell:
                    link = cell['same_as']
                    source = tables[link['table']]
                    other = source['rows'][link['table_row'] - 1]
                    index = link['value_column'] - 1
                    if (source['columns'][index] != column
                            or other['geometry_id'] != row['geometry_id']
                            or other['state'] != row['state']
                            or not isinstance(other['values'][index], str)):
                        raise ValueError('Invalid two-photon cross-table reference')
                    counts['same_as'] += 1
    if counts != {'cells': 2194, 'same_as': 24, 'divergent': 1, 'uncertain_state_assignment': 36,
                  'mixed_states_summed_in_analysis': 4, 'member_of_state_sum': 12, 'resonance_exclusion': 10}:
        raise ValueError(f'Unexpected two-photon cell coverage: {counts}')
    if any(column.get('gauge') != 'velocity'
           for column in tables['S7']['columns'] if column['observable'] == 'strength'):
        raise ValueError('Corrected TD-DFT velocity gauge was lost')

    expected = {'Pyridine': [4, 5, 6, 7], 'Pyrimidine': [6, 7]}
    if {group['molecule']: group['strength_value_columns'] for group in archive['state_sums']} != expected:
        raise ValueError('Corrected mixed-state combinations were lost')
    for group in archive['state_sums']:
        table = tables[group['table']]
        for member in group['members']:
            row = table['rows'][member['table_row'] - 1]
            if ((row['molecule'], row['state']) != (group['molecule'], member['state'])
                    or any('member_of_state_sum' not in row['values'][index - 1].get('flags', ())
                           for index in group['strength_value_columns'])):
                raise ValueError('Invalid member of a two-photon state sum')

    first, second = archive['exclusions']
    if (len(first['rows']), len(second['rows'])) != (12, 9):
        raise ValueError('Incomplete two-photon exclusion tables')
    if sum(isinstance(row['value'], dict) and row['value'].get('status') == 'divergent'
           for row in second['rows']) != 3:
        raise ValueError('Divergent two-photon exclusion strengths were lost')
    print('Validated two-photon reference tables, corrected method tables and exclusions.')


if __name__ == '__main__':
    main()
