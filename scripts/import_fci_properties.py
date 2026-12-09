"""Import Tables I–XI of Damour et al.'s published 2023 supplement.

Usage: python -P scripts/import_fci_properties.py ct2c01111_si_002.pdf
Requires PyMuPDF. Values retain the original table precision and conventions.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    'I': ('BH', [True]), 'II': ('HCl', [True]),
    'III': ('H2O', [True, False, True]), 'IV': ('H2S', [False, True]),
    'V': ('BF', [True]), 'VI': ('CO', [True]), 'VII': ('H2CO', [False]),
    'VIII': ('H2CS', [False]), 'IX': ('HNO', [False]), 'X': ('FCH', [True]),
    'XI': ('H2CSi', [False, True]),
}
METHODS = {'CCSD', 'CCSDT', 'CCSDTQ', 'CCSDTQP', 'CIPSI', 'exFCI'}
NUMBER = re.compile(r'([+−-]?\d+\.\d+)(?:\((\d+)\))?')
BASIS = re.compile(r'aug-cc-pV[DTQ5]Z|6-31\+G\(d\)')


def result(observable, printed, unit, method, basis, source, gauge=None):
    match = NUMBER.fullmatch(printed)
    if match is None:
        raise ValueError(f'Unexpected numeric cell {printed}')
    measurement = dict(observable=observable, value=float(match[1].replace('−', '-')),
                       printed_value=printed, unit=unit, method=method, basis=basis, source=source)
    if gauge:
        measurement['gauge'] = gauge
    if match[2] is not None:
        decimals = len(match[1].split('.')[1])
        measurement['error_estimate'] = int(match[2]) / 10**decimals
        measurement['error_type'] = 'exFCI extrapolation estimate'
    return measurement


def parse_table(text, roman, page):
    formula, strengths = TABLES[roman]
    lines = [line.strip() for line in text.replace('\r', '').splitlines() if line.strip()]
    first_basis = next(i for i, line in enumerate(lines) if BASIS.fullmatch(line))
    labels = [line for line in lines[:lines.index('Basis')] if re.match(r'^1(?:Σ|Π|A|B)', line)]
    if len(labels) != len(strengths) + 1:
        raise ValueError(f'Table {roman}: unexpected state labels {labels}')
    geometry = f'fci2023-{formula}-geometry'
    molecule = dict(molecule=formula, geometry_id=geometry, states=[
        dict(id=f'fci2023-{formula}-GS', label=labels[0], kind='ground_state', multiplicity=1, properties=[]),
        *[dict(id=f'fci2023-{formula}-ES{i}', label=label, kind='excited_state', multiplicity=1, properties=[])
          for i, label in enumerate(labels[1:], 1)],
    ], transitions=[])
    for i, state in enumerate(molecule['states'][1:], 1):
        molecule['transitions'].append(dict(id=f'fci2023-{formula}-transition-{i}',
            initial_state_id=molecule['states'][0]['id'], final_state_id=state['id'],
            initial_state_label=labels[0], final_state_label=state['label'],
            process='vertical_excitation', geometry_id=geometry, results=[]))
    basis = None
    index = first_basis
    rows = 0
    while index < len(lines):
        line = lines[index]
        if BASIS.fullmatch(line):
            basis = '6-31+G*' if line == '6-31+G(d)' else line
            index += 1
            continue
        if line not in METHODS:
            if line.isdigit() and index == len(lines) - 1:
                break
            raise ValueError(f'Table {roman}: unexpected method {line}')
        method = line
        index += 1
        cells = []
        while index < len(lines) and NUMBER.fullmatch(lines[index]):
            cells.append(lines[index])
            index += 1
        gauges = ['length', 'velocity', 'mixed'] if method in {'CIPSI', 'exFCI'} else ['length']
        expected = 1 + sum(2 + (len(gauges) if present else 0) for present in strengths)
        if len(cells) != expected:
            raise ValueError(f'Table {roman} {basis}/{method}: {len(cells)} values, expected {expected}')
        source = dict(table=roman, pdf_page=page)
        molecule['states'][0]['properties'].append(result('dipole_moment_magnitude', cells.pop(0), 'D', method, basis, source))
        for state, transition, has_strength in zip(molecule['states'][1:], molecule['transitions'], strengths):
            transition['results'].append(result('energy', cells.pop(0), 'eV', method, basis, source))
            if has_strength:
                transition['results'].extend(result('oscillator_strength', cells.pop(0), '1', method, basis, source, gauge)
                                             for gauge in gauges)
            state['properties'].append(result('dipole_moment_magnitude', cells.pop(0), 'D', method, basis, source))
        if cells:
            raise ValueError(f'Table {roman}: unconsumed values')
        rows += 1
    molecule['method_basis_rows'] = rows
    return molecule


def import_pdf(path):
    document = pymupdf.open(path)
    if len(document) != 9 or 'Damour' not in document[0].get_text():
        raise ValueError('Expected the nine-page Damour et al. supplement')
    molecules = []
    for page in document:
        pieces = re.split(r'TABLE ([IVX]+)\. ', page.get_text())
        for roman, text in zip(pieces[1::2], pieces[2::2]):
            if roman in TABLES:
                molecules.append(parse_table(text, roman, page.number + 1))
    if len(molecules) != 11 or sum(len(m['states']) for m in molecules) != 26:
        raise ValueError('Incomplete 11-molecule, 26-state property dataset')
    geometry_path = ROOT / 'data/properties/fci-geometries.json'
    if geometry_path.exists():
        geometries = {g['molecule']: g for g in json.loads(geometry_path.read_text())['geometries']}
        for molecule in molecules:
            molecule['molecule_id'] = geometries[molecule['molecule']]['molecule_id']
            molecule['canonical_geometry_id'] = geometries[molecule['molecule']]['canonical_geometry_id']
    return dict(schema_version=2, collection='FCI_PROPERTIES_2023', source=dict(
        publication_doi='10.1021/acs.jctc.2c01111', supplement_doi='10.1021/acs.jctc.2c01111.s002',
        download_url='https://ndownloader.figshare.com/files/38638534',
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), tables='I–XI',
        dipole_convention='Magnitude in Debye, as tabulated. CC dipoles are orbital-relaxed LR values.',
        state_convention='Printed leading 1 denotes singlet multiplicity. GS/ES IDs are local to this source.',
        geometry_convention='Original .s001 coordinates and their verified canonical links are in fci-geometries.json.',
        missing_convention='Properties absent from the source table are omitted.'), molecules=molecules)


if __name__ == '__main__':
    data = import_pdf(Path(sys.argv[1]))
    destination = ROOT / 'data/properties/fci-2023.json'
    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print('Imported', len(data['molecules']), 'molecules and', sum(len(m['states']) for m in data['molecules']), 'states.')
