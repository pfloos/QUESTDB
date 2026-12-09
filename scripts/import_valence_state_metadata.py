"""Import valence-state descriptions without changing any reference energy.

Usage: python -P scripts/import_valence_state_metadata.py arxiv.html published.html
Requires beautifulsoup4. Both HTML files must be the public versions cited below.
States are bound using three or more identical FCI values across four bases;
all source energy vectors are independently checked against the published HTML.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from catalog import state_id

BASES = ['6-31+G*', 'aug-cc-pVDZ', 'aug-cc-pVTZ', 'aug-cc-pVQZ']
TABLES = {'T1', 'T3', 'T4', 'T5', 'T8', 'T9'}


def plain_latex(value):
    value = value.replace(r'\prime', "'")
    for latex, symbol in [('Sigma', 'Σ'), ('Pi', 'Π'), ('Delta', 'Δ'), ('sigma', 'σ'), ('pi', 'π')]:
        value = value.replace('\\' + latex, symbol)
    while re.search(r'\\mathrm\{([^{}]*)\}', value):
        value = re.sub(r'\\mathrm\{([^{}]*)\}', r'\1', value)
    return value.replace('{', '').replace('}', '').replace('~', ' ').strip()


def scalars(cells):
    result = []
    for cell in cells:
        text = cell.get_text(' ', strip=True)
        numbers = re.findall(r'(?<![\d.])\d+\.\d+', text)
        result.append(float(numbers[-1]) if numbers else None)
    return result


def references():
    result = []
    for path in sorted((ROOT / 'charged/valence_IPs').glob('*.json')):
        for sector, entries in json.loads(path.read_text()).items():
            sci = next(item['sCI']['Energy'] for item in entries if 'sCI' in item)
            for i in range(max(len(values) for values in sci.values())):
                values = [sci.get(basis, [])[i] if len(sci.get(basis, [])) > i else None for basis in BASES]
                result.append(dict(path=path.relative_to(ROOT).as_posix(), sector=sector, root=i + 1, values=values))
    if len(result) != 100:
        raise ValueError('Expected 58 valence IPs and 42 satellites')
    return result


def import_html(arxiv_path, published_path):
    published = BeautifulSoup(published_path.read_text(), 'html.parser')
    published_vectors = []
    for table in published.find_all('table'):
        if not table.find('thead'):
            continue
        for row in table.find_all('tr'):
            if row.find_parent('table') is not table:
                continue
            cells = row.find_all(['td', 'th'], recursive=False)
            if cells and cells[0].get_text(strip=True) == 'FCI':
                values = scalars(cells[1:])
                if len(values) == 12:
                    section = table.find_parent('section')['id']
                    for i in range(0, 12, 4):
                        if any(v is not None for v in values[i:i + 4]):
                            published_vectors.append((section, values[i:i + 4]))
    if len(published_vectors) != 100:
        raise ValueError('Expected 100 published FCI energy vectors')
    refs = references()
    states = {}
    disagreements = []
    arxiv = BeautifulSoup(arxiv_path.read_text(), 'html.parser')
    for table in arxiv.select('table.ltx_tabular'):
        if table['id'].split('.')[1] not in TABLES:
            continue
        labels = []
        for row in table.find_all('tr'):
            cells = row.find_all(['td', 'th'], recursive=False)
            if not cells:
                continue
            kind = cells[0].get_text(' ', strip=True)
            if kind == 'State/Conf.':
                labels = []
                for cell in cells[1:]:
                    labels.extend([[m['alttext'] for m in cell.find_all('math')]] * (int(cell.get('colspan', 1)) // 4))
            if kind != 'FCI':
                continue
            values = scalars(cells[1:])
            if len(values) != 12:
                raise ValueError('Unexpected FCI table shape')
            for i, label in enumerate(labels):
                if not label:
                    continue
                if len(label) != 2:
                    raise ValueError(f'Unexpected state/configuration labels: {label}')
                vector = values[i * 4:i * 4 + 4]
                official = [section for section, v in published_vectors if v == vector]
                candidates = [ref for ref in refs if sum(a is not None and b is not None and abs(a - b) < 1e-8
                              for a, b in zip(ref['values'], vector)) >= 3]
                if len(official) != 1 or len(candidates) != 1:
                    raise ValueError(f'Nonunique source/state binding: {label}, {vector}, {candidates}')
                ref = candidates[0]
                sid = state_id(ref['path'], ref['sector'], ref['root'])
                if sid in states:
                    raise ValueError('Duplicate bound state')
                source = dict(publication_doi='10.1021/acs.jctc.4c00216',
                              published_table=official[0].removeprefix('tbl'), arxiv_version='2402.13877v2',
                              arxiv_table_id=table['id'], state_latex=label[0], configuration_latex=label[1])
                state_text = plain_latex(label[0])
                match = re.fullmatch(r'(?:(\d+)\s*)?\^(\d+)(.+)', state_text)
                if match is None:
                    raise ValueError(f'Unknown state syntax {state_text}')
                symmetry_root, multiplicity, symmetry = match.groups()
                occupations = [dict(orbital=plain_latex(orbital), orbital_latex=orbital,
                                    electron_change=int(delta))
                               for orbital, delta in re.findall(r'\(([^()]*)\)\^\{(-?\d+)\}', label[1])]
                if not occupations:
                    raise ValueError('Missing source orbital occupations')
                change = sum(o['electron_change'] for o in occupations)
                holes = -sum(min(0, o['electron_change']) for o in occupations)
                particles = sum(max(0, o['electron_change']) for o in occupations)
                notes = []
                if change != -1:
                    notes.append('Printed configuration changes the electron count by ' + str(change) +
                                 ', rather than -1. Source label retained for author review; no missing hole inferred.')
                if Path(ref['path']).stem in {'nh3', 'ph3'} and any('_g' in o['orbital'] for o in occupations):
                    notes.append('Printed orbital has a g subscript for a C3v molecule. Source notation retained for author review.')
                if not symmetry_root:
                    notes.append('Source omits the symmetry-root number; no root number inferred from energy order.')
                electronic_label = ((symmetry_root + ' ') if symmetry_root else '') + '^' + multiplicity + ' ' + symmetry
                states[sid] = dict(source_file=ref['path'], sector=ref['sector'], root=ref['root'],
                    electronic_state_label=electronic_label, multiplicity=int(multiplicity),
                    symmetry=symmetry, symmetry_root=int(symmetry_root) if symmetry_root else None,
                    configuration=dict(label=plain_latex(label[1]), latex=label[1],
                        occupations=occupations, electron_number_change=change,
                        character=f'{holes}h{particles}p' if change == -1 else None),
                    source=source, source_label_review_notes=notes,
                    reference_binding=dict(method='sCI / published FCI', basis_order=BASES,
                        repository_values=ref['values'], published_values=vector,
                        identical_bases=sum(a is not None and a == b for a,b in zip(ref['values'],vector))))
                for basis, a, b in zip(BASES, ref['values'], vector):
                    if a != b:
                        disagreements.append(dict(state_id=sid,source_file=ref['path'],sector=ref['sector'],root=ref['root'],
                                                  basis=basis, repository_value=a, published_value=b))
    by_label = {}
    for state in states.values():
        by_label.setdefault((state['source_file'], state['electronic_state_label']), []).append(state)
    for group in by_label.values():
        if len(group) > 1:
            for state in group:
                state['source_label_review_notes'].append(
                    'Printed symmetry/root label also identifies another state in this molecule; source sector and array root remain distinct.')
    if len(states) != 100 or sum(s['sector'] == 'IP' for s in states.values()) != 58:
        raise ValueError('Incomplete 100-state assignment')
    return dict(schema_version=2, source=dict(publication_doi='10.1021/acs.jctc.4c00216',
        labels_url='https://arxiv.org/html/2402.13877v2',
        published_values_url='https://pmc.ncbi.nlm.nih.gov/articles/PMC11171335/',
        label_html_sha256=hashlib.sha256(arxiv_path.read_bytes()).hexdigest(),
        published_html_sha256=hashlib.sha256(published_path.read_bytes()).hexdigest()),
        notes=['State labels and dominant configurations are source annotations, not exact wavefunctions.',
               'Binding requires at least three identical FCI energies across four bases and a unique source/state match.',
               'Every source FCI vector was independently checked against the published article.',
               'All existing repository energies and their uncertainties are preserved.',
               'Known inconsistencies in printed configurations are retained and explicitly marked for author review.'],
        states=states, reference_disagreements=disagreements)


if __name__ == '__main__':
    data = import_html(Path(sys.argv[1]), Path(sys.argv[2]))
    (ROOT / 'data/valence-state-metadata.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print('Bound',len(data['states']),'state descriptions;',len(data['reference_disagreements']),
          'source/repository reference differences retained for review.')
