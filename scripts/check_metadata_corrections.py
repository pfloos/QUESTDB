"""Validate state assignments against the committed subset workbooks."""
import json
from collections import Counter
from pathlib import Path
import sys

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from catalog import state_id
from workbooks import primary_rows, symmetry
from molecular_data import NEUTRAL_COLLECTIONS, molecular_documents, state_transitions, excitation_fields


def main():
    ledger = json.loads((ROOT / 'data/audits/metadata-corrections-2026-12-09.json').read_text())
    rows = {}
    counts_by_collection = {}
    for record in molecular_documents(ROOT / 'data/molecular'):
        group = record['collection']
        if group not in NEUTRAL_COLLECTIONS:
            continue
        counter = counts_by_collection.setdefault(group, Counter())
        for state, transition in state_transitions(record):
            row = excitation_fields(record, state, transition)
            counter[row['Spin']] += 1
            rows[transition['id']] = (group, state, row)
    workbooks = {}
    for correction in ledger['corrections']:
        path = correction['json_path']
        group, state, row = rows[correction['state_id']]
        if state['source']['path'] != path:
            raise ValueError(f'{path}: wrong historical source')
        for field, value in correction['new'].items():
            if row[field] != value:
                raise ValueError(f'{path}: wrong corrected {field}')
        source = correction['source']
        if source['path'] not in workbooks:
            workbooks[source['path']] = load_workbook(ROOT / source['path'], data_only=True)
        sheet = workbooks[source['path']][source['sheet']]
        sources, _, _, _ = primary_rows(sheet, group, {}, {'species'})
        parsed = next(r for r in sources if r['source']['row'] == source['row'])
        if symmetry(row['State']) != symmetry(parsed['label']) or row['Spin'] != parsed['spin']:
            raise ValueError(f'{path}: corrected metadata disagree with repository spreadsheet')
        identifier = state_id(path, row['Molecule'].strip(), row['State'].strip(), state['source']['occurrence'])
        if identifier != correction['state_id']:
            raise ValueError(f'{path}: changed a historical state ID')
    master = load_workbook(ROOT / 'data/xlsx/QUEST-All.xlsx', data_only=True)
    for edit in ledger['all_workbook_edits']:
        if master[edit['sheet']][edit['cell']].value != edit['value']:
            raise ValueError(f"Master workbook disagreement at {edit['sheet']} {edit['cell']}")
    for spin, cell in [(2, 'F285'), (4, 'F286')]:
        count = sum(master['RAD'].cell(n, 6).value == spin for n in range(3, 284))
        if master['RAD'][cell].value != count:
            raise ValueError(f'Stale RAD spin count at {cell}')
    header_ledger = json.loads((ROOT / 'data/audits/workbook-header-corrections-2026-12-09.json').read_text())
    for correction in header_ledger['corrections']:
        workbook = load_workbook(ROOT / correction['path'], data_only=True)
        if workbook[correction['sheet']][correction['cell']].value != correction['new']:
            raise ValueError('A reviewed benchmark multiplicity header changed')
    documentation = (ROOT / 'data/README.md').read_text().splitlines()
    headers = [field.strip() for field in next(line for line in documentation if line.startswith('| Subset')).split('|')[1:-1]]
    totals = sum(counts_by_collection.values(), Counter())
    for label, counts in [('Rad', counts_by_collection['RAD']), ('QUEST', totals)]:
        fields = [field.strip() for field in next(line for line in documentation if line.startswith('| **' + label + '**')).split('|')[1:-1]]
        for name, spin in [('S',1),('T',3),('D',2),('Q',4)]:
            reported = fields[headers.index(name)]
            if reported and int(reported) != counts[spin]:
                raise ValueError(f'Stale {label} {name} count in data README')
    print(f"Validated {len(ledger['corrections'])} assignments, historical IDs, and master workbook metadata.")


if __name__ == '__main__':
    main()
