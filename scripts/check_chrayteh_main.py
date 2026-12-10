"""Check coverage, provenance, and source distinctions in the Chrayteh archive."""

from collections import Counter
import json
from pathlib import Path
import re


def main():
    path = Path(__file__).resolve().parents[1] / 'data/properties/chrayteh-2021-main.json'
    archive = json.loads(path.read_text(encoding='utf-8'))
    geometries = {item['id']: item for item in archive['geometries']}
    if len(archive['geometries']) != 22 or len(geometries) != 22:
        raise ValueError('Incomplete Chrayteh geometries')
    expected = ((16, 9), (16, 9), (16, 6), (16, 4), (16, 9), (16, 9),
                (17, 8), (15, 4), (15, 8), (15, 9), (15, 11), (15, 4), (15, 4), (15, 6))
    counts = Counter()
    disputed = []
    for table, (row_count, width) in zip(archive['tables'], expected, strict=True):
        columns = table['columns']
        rows = table['rows']
        if (len(rows), len(columns), len({(row['basis'], row['method']) for row in rows})) != (
                row_count, width, row_count):
            raise ValueError('Unexpected Chrayteh table shape or duplicate calculation row')
        for column in columns:
            geometry = geometries[column['geometry_id']]
            if (column['molecule'], column['geometry']) != (geometry['molecule'], geometry['geometry_label']):
                raise ValueError('Chrayteh property references a different geometry')

        for row in [*rows, table['tbe']]:
            if len(row['values']) != width:
                raise ValueError('Unexpected number of Chrayteh value columns')
            for value in row['values']:
                if value is None:
                    counts['blank_cc_cell'] += 1
                elif re.fullmatch(r'-?\d+\.\d{3}', value):
                    counts['tbe' if row is table['tbe'] else 'cc'] += 1
                else:
                    raise ValueError('Chrayteh source precision was lost')
            for index, sources in row.get('comparisons', {}).items():
                if not 1 <= int(index) <= width:
                    raise ValueError('Invalid Chrayteh comparison column')
                value = row['values'][int(index) - 1]
                for source in sources:
                    relation = ('equal_at_printed_precision' if value == source['printed_value']
                                else 'different_reported_value')
                    if value is None or relation != source['relation'] or not re.fullmatch(r'[0-9a-f]{40}', source['revision']):
                        raise ValueError('Inconsistent Chrayteh comparison link')
                    counts[relation] += 1

        for column, value in zip(columns, table['cbs']['values'], strict=True):
            if value is None:
                counts['blank_cbs_cell'] += 1
                continue
            counts['cbs'] += 1
            if value.get('status') == 'table_prose_disagreement':
                disputed.append((column['molecule'], column['geometry'], value['estimate'], value['uncertainty'],
                                 value['prose_estimate'], value['prose_uncertainty']))
    if counts != {'cc': 1559, 'tbe': 100, 'cbs': 99, 'blank_cc_cell': 3, 'blank_cbs_cell': 1,
                  'equal_at_printed_precision': 392, 'different_reported_value': 4}:
        raise ValueError(f'Unexpected Chrayteh coverage: {counts}')
    if disputed != [('Hydrogen sulfide', 'GS', '0.72', '0.01', '0.72', '0.02'),
                    ('Thioformaldehyde', 'GS', '0.088', '0.01', '0.88', '0.01'),
                    ('Thioformaldehyde', 'S1', '0.089', '0.01', '0.89', '0.01')]:
        raise ValueError('The Chrayteh CBS source disagreements were altered')
    print('Validated Chrayteh basis-set series and reference archive.')


if __name__ == '__main__':
    main()
