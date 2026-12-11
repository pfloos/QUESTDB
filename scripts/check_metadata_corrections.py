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
from molecular_data import NEUTRAL_COLLECTIONS, molecular_documents, state_transitions, excitation_fields, read_molecule
from multireference import read_document


def check_cno_review():
    path = ROOT / 'data/json/RAD/CNO.json'
    doc = read_molecule(path)
    table = read_document(ROOT, ROOT / 'data/cas/docx/cno_mrpt.docx')['tables'][0]
    ledger = json.loads((ROOT / 'data/audits/p5-cno-multireference-corrections.json').read_text())['records']
    assert len(ledger) == 28
    for entry in ledger:
        t, = [t for t in doc['transitions'] if t['final_state_id'] == entry['state_id']]
        origin = entry['source']
        row = next(r for r in table['rows'] if r['row'] == origin['row'])
        expected = row['energies'][origin['column'] - 4][origin['source_variant'] - 1]['value']
        result, = [r for r in t['results'] if r['method'] == entry['method'] and r['basis'] == entry['basis']
                   and r['source'] == origin]
        assert expected == result['value'] == entry['value'], entry
    print('Verified 28 source-reviewed CNO quartet multireference energies.')


def check_author_confirmations():
    ledger=json.loads((ROOT/'data/audits/p5-author-confirmations-2026-12-11.json').read_text())
    f=ledger['formamide']
    doc=read_molecule(ROOT/f['path'])
    state,transition=next((s,t) for s,t in state_transitions(doc) if t['id']==f['state_id'])
    assert state['character']==f['current']['character']=='valence'
    assert state['transition_type']==f['current']['transition_type']=='ppi'
    assert transition['orbital_character']==f['current']['orbital_character']
    assert excitation_fields(doc,state,transition)['V/R']=='V'
    assert excitation_fields(doc,state,transition)['Type']=='ppi'
    master=load_workbook(ROOT/f['master_workbook']['path'],data_only=True)['MAIN']
    for cell,change in f['master_workbook']['cells'].items():
        assert master[cell].value==change['current']
    # The workbook's live formulas are preserved, and the saved counts match
    # the actual current rows; do not lock future changes to a stale cache.
    assert master['H932'].value==sum(master.cell(i,8).value=='ppi' for i in range(3,930))
    assert master['F933'].value==sum(master.cell(i,7).value=='V' for i in range(3,930))
    i=ledger['indacene_basis']
    sh=load_workbook(ROOT/i['path'],data_only=True)[i['sheet']]
    assert sh[i['cell']].value==i['printed_header']
    doc=read_molecule(ROOT/'data/json/CHROM/indacene.json')
    linked=[r for _,t in state_transitions(doc) for r in t['results']
            if r['source'].get('method_header_cell')==i['cell'] and r['source'].get('sheet')==i['sheet']]
    assert linked and all(r['basis']==i['normalized_basis'] and not r.get('basis_status') for r in linked)
    print('Validated author-confirmed Indacene basis and formamide valence character, including master workbook counts.')


def main():
    check_cno_review()
    check_author_confirmations()
    ledger = json.loads((ROOT / 'data/audits/metadata-corrections-2026-12-09.json').read_text())
    rows = {}
    counts_by_collection = {}
    for record in molecular_documents(ROOT):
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
