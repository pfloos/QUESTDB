"""Import primary property tables and geometries from the corrected ESA SI.

Usage: python -P scripts/import_esa_properties.py ct6c00505_si_001.pdf
Requires PyMuPDF. Numeric columns are read spatially to preserve missing cells.
"""
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from structured import basis_name, split_level
from geometry_matching import annotate_geometries

TABLE_PAGES = {
    1: (15, 15), 2: (16, 16), 3: (17, 17), 4: (18, 18), 5: (19, 19), 6: (20, 20),
    7: (22, 24), 8: (25, 27), 9: (28, 30), 10: (31, 33), 11: (34, 36), 12: (37, 39),
    13: (41, 43), 14: (45, 47), 15: (48, 50), 16: (51, 53), 17: (54, 56), 18: (57, 59),
    19: (61, 61), 20: (63, 63), 21: (64, 64), 22: (65, 65), 23: (66, 66), 24: (67, 67),
    25: (68, 68), 26: (70, 72), 27: (73, 75), 28: (76, 78), 29: (79, 81), 30: (82, 84),
    31: (85, 87), 32: (89, 91), 33: (93, 95), 34: (96, 98), 35: (99, 101),
    36: (102, 104), 37: (105, 107),
    **{table: (table + 67, table + 67) for table in range(49, 57)},
    **{table: (table + 68, table + 68) for table in range(57, 65)},
}
NUMBER = re.compile(r'[+−-]?\d+\.\d+')
STATE_START = re.compile(r'(?<![\w])\d+\s*[ABDEΣΠΔΦ]')
SPECIES = ['Acetone', 'Acrolein', 'Ammonia', 'Benzene', 'Butadiene', 'Carbon monoxide',
           'Cyclopentadiene', 'Cyclopropene', 'Diazirine', 'Diazomethane', 'Formaldehyde',
           'Furane', 'Furan', 'Glyoxal', 'Ketene', 'Methylenecyclopropene', 'Pyrazine',
           'Pyridazine', 'Pyrrole', 'Silylidene', 'Tetrazine', 'Thiophene', 'Water', 'Hexatriene', 'Pyridine', 'Pyrimidine']
HEADERS = {'∆E0,n': ('energy', 'eV', None), '∆Em,n': ('energy', 'eV', None),
           'f l': ('oscillator_strength', '1', 'length'),
           'f v': ('oscillator_strength', '1', 'velocity'),
           'f m': ('oscillator_strength', '1', 'mixed')}


def spatial_rows(page):
    words = [w for w in page.get_text('words') if w[4] != f'S{page.number + 1}']
    headers = [w for w in words if w[4].casefold() == 'molecule']
    if len(headers) != 1:
        raise ValueError(f'Page {page.number + 1}: missing molecule header')
    header = headers[0]
    if header[3] - header[1] > header[2] - header[0]:
        transform = pymupdf.Matrix(0, 1, -1, 0, page.rect.height, 0)
        words = [(*tuple(pymupdf.Rect(w[:4]) * transform), *w[4:]) for w in words]
        header = next(w for w in words if w[4].casefold() == 'molecule')
    numbers = [w for w in words if w[1] > header[3] and NUMBER.fullmatch(w[4])]
    clusters = []
    for word in sorted(numbers, key=lambda w: (w[0] + w[2]) / 2):
        center = (word[0] + word[2]) / 2
        if not clusters or center - statistics.mean(clusters[-1]) > 9:
            clusters.append([center])
        else:
            clusters[-1].append(center)
    centers = [statistics.mean(cluster) for cluster in clusters]
    baselines = []
    for word in sorted(numbers, key=lambda w: (w[1] + w[3]) / 2):
        center = (word[1] + word[3]) / 2
        if not baselines or center - statistics.mean(baselines[-1]) > 3:
            baselines.append([center])
        else:
            baselines[-1].append(center)
    rows = []
    for baseline in baselines:
        center = statistics.mean(baseline)
        line = sorted([w for w in words if abs((w[1] + w[3]) / 2 - center) < 3], key=lambda w: w[0])
        values = [None] * len(centers)
        labels = []
        for word in line:
            if NUMBER.fullmatch(word[4]):
                column = min(range(len(centers)), key=lambda i: abs((word[0] + word[2]) / 2 - centers[i]))
                if values[column] is not None:
                    raise ValueError(f'Page {page.number + 1}: colliding numeric cells')
                values[column] = word[4]
            elif word[2] < centers[0] - 6:
                labels.append(word[4])
        rows.append((' '.join(labels), values))
    return rows


def method_level(level, table):
    level = level.replace('CAMB3LYP', 'CAM-B3LYP').replace('BH&HLYP', 'BHandHLYP').replace('LC=BLYP', 'LC-BLYP')
    if table in {13, 32}:
        return 'ISR-ADC(2)', basis_name(level)
    method, basis = split_level(level, 'd-aug-cc-pVTZ')
    if any(name in method for name in ['B3LYP', 'BHandHLYP', 'LC-BLYP']):
        prefix = 'QR' if table >= 19 and table not in range(49, 57) else 'LR'
        functional = re.sub(r'^(?:LR-|QR-|TDDFT/|TDA/)+', '', method)
        functional = re.sub(r'\s*\(.*', '', functional)
        method = prefix + ('-TDA/' if '(TDA)' in level else '-TDDFT/') + functional
    return method, basis


def columns(page, table, width):
    fields = page.get_text().splitlines()
    start = next(i for i, f in enumerate(fields) if f.casefold() == 'molecule')
    first = next(i for i in range(start, len(fields)) if fields[i] in HEADERS)
    headers = fields[first:first + width]
    if any(header not in HEADERS for header in headers):
        raise ValueError(f'S{table}: unknown observable headers {headers}')
    offsets = [i for i, header in enumerate(headers) if HEADERS[header][0] == 'energy']
    if table in {49, 57}:
        levels = ['LR-CC3/dAVTZ' if table == 49 else 'QR-CC3/dAVTZ']
    else:
        levels = fields[start - len(offsets):start]
    result = []
    for level, first, last in zip(levels, offsets, [*offsets[1:], width]):
        method, basis = method_level(level, table)
        result.extend((method, basis, *HEADERS[header]) for header in headers[first:last])
    if len(result) != width:
        raise ValueError(f'S{table}: incomplete column mapping')
    return result


def row_labels(text, molecule):
    for name in sorted(SPECIES, key=len, reverse=True):
        if text.startswith(name + ' '):
            molecule = 'Furan' if name == 'Furane' else name
            text = text[len(name):].strip()
            break
    geometry = re.match(r'^S([012])\s+', text)
    if geometry:
        text = text[geometry.end():]
    offsets = [match.start() for match in STATE_START.finditer(text)]
    if not offsets or text[:offsets[0]].strip():
        raise ValueError(f'Unrecognized molecule or geometry prefix {text}')
    labels = [text[a:b].strip() for a, b in zip(offsets, [*offsets[1:], len(text)])]
    if not molecule or not labels:
        raise ValueError(f'Unrecognized state metadata {text}')
    return molecule, ('S' + geometry[1]) if geometry else None, labels


def state_code(label):
    return re.sub(r'\s+', '', label.split('(', 1)[0])


def transition_record(molecule, initial, final, geometry, process):
    legacy_molecule = 'Furane' if molecule == 'Furan' else molecule
    key = '|'.join([legacy_molecule, initial, final])
    if geometry != 'S0':
        key += '|' + geometry
    identifier = 'esa-' + hashlib.sha256(key.encode()).hexdigest()[:16]
    def state_id(label):
        return 'esa-state-' + hashlib.sha256((legacy_molecule + '|' + label).encode()).hexdigest()[:16]
    return dict(id=identifier, process=process, molecule=molecule,
                geometry_id=f'esa-{molecule.lower().replace(" ", "-")}-{geometry}', geometry_label=geometry,
                initial_state_id=state_id(initial), final_state_id=state_id(final),
                initial_state_label=initial, final_state_label=final, results=[])


def extract_geometries(document, digest):
    text = '\n'.join(page.get_text() for page in document[3:13])
    sections = re.split(r'S1\.(\d+)\n', text)
    geometries = []
    for number, body in zip(sections[1::2], sections[2::2]):
        lines = [line.strip() for line in body.splitlines() if line.strip() and not re.fullmatch(r'S\d+', line)]
        title = lines.pop(0)
        match = re.match(r'(.+?)\s+(S[012])', title)
        if match is None:
            raise ValueError(f'Unexpected geometry title {title}')
        molecule, label = match.groups()
        level = 'CC3/aug-cc-pVTZ'
        if lines[0].startswith(('CC3', 'CCSD')):
            level = lines.pop(0)
        atoms = []
        while lines:
            element, *coordinates = lines[:4]
            if not re.fullmatch(r'[A-Z][a-z]?', element) or len(coordinates) != 3 or not all(NUMBER.fullmatch(c) for c in coordinates):
                raise ValueError(f'Unexpected atom in geometry S1.{number}: {lines[:4]}')
            atoms.append(dict(element=element, coordinates=[float(c) for c in coordinates]))
            del lines[:4]
        geometries.append(dict(id=f'esa-{molecule.lower().replace(" ", "-")}-{label}', molecule=molecule,
                               label=label, source_title=title, coordinate_unit='bohr',
                               optimization_level=level, atoms=atoms, source_section='S1.' + number))
    if len(geometries) != 30:
        raise ValueError('Expected all 30 source geometries')
    annotate_geometries(ROOT, geometries)
    return dict(schema_version=2, source_sha256=digest, source_doi='10.1021/acs.jctc.6c00505.s001', geometries=geometries)


def parse_document(path):
    document = pymupdf.open(path)
    if len(document) != 134 or 'Excited' not in document[0].get_text():
        raise ValueError('Expected the corrected 134-page ESA supplement')
    datasets = {name: {} for name in ['ground-absorption', 'ground-geometry', 'relaxed-absorption', 'relaxed-geometry']}
    counts = {}
    relaxed_reference = []
    for table, (first, last) in TABLE_PAGES.items():
        absorption = table < 19 or 49 <= table <= 56
        relaxed = table >= 49
        dataset = datasets[('relaxed' if relaxed else 'ground') + ('-absorption' if absorption else '-geometry')]
        molecule = None
        seen = []
        for page_number in range(first, last + 1):
            page = document[page_number - 1]
            rows = spatial_rows(page)
            if table == 19:
                layout = [('QR-CC3', basis_name(basis), 'transition_dipole_moment', 'a.u.', None)
                          for basis in ['AVDZ', 'dAVDZ', 'tAVDZ', 'AVTZ', 'dAVTZ', 'tAVTZ', 'AVQZ', 'dAVQZ']]
            else:
                layout = columns(page, table, len(rows[0][1]))
            for row_number, (text, values) in enumerate(rows, 1):
                molecule, geometry, labels = row_labels(text, molecule)
                if table == 53:
                    reference = relaxed_reference[len(seen)]
                    if (molecule, state_code(labels[0])) != reference[:2]:
                        raise ValueError('S53 row ordering disagrees with S49 geometry assignments')
                    geometry = reference[2]
                geometry = geometry or 'S0'
                if absorption:
                    initial, final = 'Ground state', state_code(labels[0])
                else:
                    if len(labels) == 4 and table == 57:
                        initial, final = state_code(labels[0]), state_code(labels[2])
                    elif len(labels) == 2:
                        initial, final = map(state_code, labels)
                    else:
                        raise ValueError(f'S{table}: unexpected state columns {labels}')
                key = molecule, initial, final, geometry
                if key in seen:
                    raise ValueError(f'S{table}: duplicate transition {key}')
                seen.append(key)
                transition = dataset.setdefault(key, transition_record(molecule, initial, final, geometry,
                                                    'vertical_excitation' if absorption else 'excited_state_absorption'))
                source = dict(table=f'S{table}', pdf_page=page_number, table_row=row_number, original_labels=labels)
                if table == 53:
                    source['geometry_assignment'] = 'S49 matching molecule and state order'
                for (method, basis, observable, unit, gauge), printed in zip(layout, values):
                    result = dict(method=method, basis=basis, observable=observable, unit=unit,
                                  value=None if printed is None else float(printed.replace('−', '-')),
                                  printed_value=printed, source=source)
                    if gauge:
                        result['gauge'] = gauge
                    transition['results'].append(result)
                if table == 49:
                    relaxed_reference.append((molecule, final, geometry))
        counts[str(table)] = len(seen)
        expected = 15 if table <= 6 else 11 if 19 <= table <= 25 else 53 if 26 <= table <= 37 else 16 if 49 <= table <= 56 else 14 if 57 <= table <= 64 else None
        if expected is not None and len(seen) != expected:
            raise ValueError(f'S{table}: {len(seen)} rows, expected {expected}')
    # S38 revisits one thiophene pair at four bases, including signed gauges.
    fields = document[107].get_text().splitlines()
    start = fields.index('AVDZ')
    for offset in range(4):
        basis, *values = fields[start + offset * 5:start + (offset + 1) * 5]
        key = ('Thiophene', '1A2', '1B1', 'S0')
        transition = datasets['ground-geometry'][key]
        for header, printed in zip(['∆Em,n', 'f l', 'f v', 'f m'], values):
            observable, unit, gauge = HEADERS[header]
            item = dict(method='QR-CC3', basis=basis_name(basis), observable=observable,
                        value=float(printed), printed_value=printed, unit=unit,
                        source=dict(table='S38', pdf_page=108, table_row=offset + 1))
            if gauge:
                item['gauge'] = gauge
            transition['results'].append(item)
    counts['38'] = 1
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    geometries = extract_geometries(document, digest)
    geometry_ids = {g['id'] for g in geometries['geometries']}
    geometry_by_id = {g['id']: g for g in geometries['geometries']}
    for dataset in datasets.values():
        for transition in dataset.values():
            match = geometry_by_id[transition['geometry_id']]
            if 'molecule_id' in match:
                transition['molecule_id'] = match['molecule_id']
    if any(t['geometry_id'] not in geometry_ids for dataset in datasets.values() for t in dataset.values()):
        raise ValueError('A property transition has no source geometry')
    (ROOT / 'data/properties/esa-geometries.json').write_text(json.dumps(geometries, ensure_ascii=False, indent=2) + '\n')
    source = dict(publication_doi='10.1021/acs.jctc.5c00159', supplement_doi='10.1021/acs.jctc.6c00505.s001',
                  download_url='https://ndownloader.figshare.com/files/63199622',
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  strength_convention='Corrected tabulated values, retaining signs and degeneracy conventions.',
                  state_convention='Paper-local root and symmetry labels. Leading numerals denote root order within a symmetry.',
                  geometry_convention='S0 denotes the source ground-state geometry. S1 and S2 denote distinct optimized excited-state geometries.')
    for name, transitions in datasets.items():
        output = dict(schema_version=2, collection='ESA', source=source, scope=name,
                      table_counts={str(t): counts[str(t)] for t in [*TABLE_PAGES, 38]
                                    if any(r['source']['table'] == f'S{t}' for item in transitions.values() for r in item['results'])},
                      transitions=list(transitions.values()))
        (ROOT / f'data/properties/esa-{name}.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
        print(name, len(transitions), 'transitions,', sum(len(t['results']) for t in transitions.values()), 'measurements')


if __name__ == '__main__':
    parse_document(Path(sys.argv[1]))
