"""Refresh and validate workbook measurements in the maintained molecular JSON.

python -P scripts/update_molecular_json.py --write
python -P scripts/update_molecular_json.py --check

Both commands rebuild from the Git checkout in a temporary directory. CI may
reuse an immediately preceding full build with --check --built-site site.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from molecular_data import COLLECTIONS, NEUTRAL_COLLECTIONS, NEUTRAL_DIRECTORY, collection_path, molecular_paths
from molecular_v3 import to_v2

DEPENDENCIES = ['data/audits/p5-author-confirmations-2026-12-11.json', 'data/audits/multireference-crosswalk.json', 'geometries/registry.json', 'geometries/TeX/QUEST-geometries.tex',
                'data/schema/molecule-v2.schema.json', 'data/schema/molecule-v3.schema.json', 'data/state-id-aliases.json',
                'data/valence-state-metadata.json', 'charged/core_IPs/gf2_provenance.csv',
                'data/audits/retired-json-sources.json', 'data/properties/esa-geometries.json',
                'data/properties/properties-2021-water-s18.json', 'data/properties/properties-2021-water-s19-s22.json']


def source_paths(value):
    """Find explicit source-file and benchmark-coordinate locators recursively."""
    paths = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {'path','benchmark_xyz'} and isinstance(item, str):
                paths.add(item)
            paths.update(source_paths(item))
    elif isinstance(value, list):
        for item in value:
            paths.update(source_paths(item))
    return paths


def valid_document_path(name):
    path = PurePosixPath(name)
    if (len(path.parts) != 2 or path.parts[0] not in COLLECTIONS or path.suffix != '.json'
            or not re.fullmatch(r'[A-Za-z0-9_+.-]+', path.stem) or path.stem in {'.','..'}):
        raise ValueError(f'Invalid molecular archive path: {name}')
    return path


def validate_assignment_report(report):
    for key in ['unresolved', 'unmatched_sheets', 'label_spin_conflicts', 'unresolved_benchmark_rows']:
        if key not in report or not isinstance(report[key], list):
            raise ValueError('A complete workbook-assignment report is required')
        if report[key]:
            raise ValueError(f'Unresolved source assignments ({key}); review before regenerating molecular JSON')
    return report['counts']


def expected_documents(root, site):
    report_path = site / 'data/workbook-reconciliation.json'
    if not report_path.is_file():
        raise ValueError('Molecular regeneration requires the full workbook build')
    coverage = validate_assignment_report(json.loads(report_path.read_text()))
    documents = {}
    sources = set(DEPENDENCIES)
    registry = json.loads((root / 'geometries/registry.json').read_text())
    sources.update(path.relative_to(root).as_posix() for path in (root / 'data/xlsx').glob('QUEST-*.xlsx'))
    with ZipFile(site / 'data/v3/QUESTDB-v3.zip') as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate molecular archive member')
        index = json.loads(archive.read('manifest.json'))
        for name in sorted(name for name in names if name != 'manifest.json'):
            path = valid_document_path(name)
            payload = archive.read(name)
            v3 = json.loads(payload)
            record = to_v2(v3)
            if (v3['schema_version'] != 3 or v3['schema_revision'] != 0
                    or record['collection'] != path.parts[0] or record['molecule_id'] != path.stem):
                raise ValueError(f'Molecular identity differs from archive path: {name}')
            documents[name] = payload.rstrip(b'\n') + b'\n'
            sources.update(source_paths(record))
            for geometry_id in {item.get('geometry_id') for item in record['states'] + record['transitions']} - {None}:
                sources.add(registry['geometries'][geometry_id]['xyz'])
    if coverage['linked_states'] != sum(count for collection,count in index['transitions'].items()
                                       if collection in NEUTRAL_COLLECTIONS):
        raise ValueError('Workbook assignments do not cover every neutral molecular state')
    if set(documents) != set(index['files']):
        raise ValueError('Archive manifest differs from molecular documents')
    retired = json.loads((root / 'data/audits/retired-json-sources.json').read_text())
    hashes = {}
    for name in sorted(sources - retired['file_sha256'].keys()):
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or not (root / name).is_file():
            raise ValueError(f'Invalid/missing repository source: {name}')
        with (root / name).open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = dict(schema_version=3, schema_revision=0,
                    generated_by='scripts/update_molecular_json.py',
                    files=sorted(documents), transitions=index['transitions'], historical_source_revision=retired['revision'],
                    collection_paths={group: str(collection_path(group)) for group in COLLECTIONS},
                    property_counts=index['property_counts'], source_coverage=coverage, source_sha256=hashes,
                    file_sha256={name:hashlib.sha256(payload).hexdigest() for name,payload in documents.items()})
    documents['manifest.json'] = (json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
    return documents


def repository_path(name):
    if name == 'manifest.json':
        return NEUTRAL_DIRECTORY / name
    path = valid_document_path(name)
    return collection_path(path.parts[0]) / path.name


def synchronize(root, expected, write=False):
    """Compare bytes; replace/remove only files owned by the generated manifest."""
    old_manifest = root / repository_path('manifest.json')
    previous = set(json.loads(old_manifest.read_text()).get('files', [])) if old_manifest.exists() else set()
    for name in previous:
        valid_document_path(name)
    expected_paths = {name: root / repository_path(name) for name in expected}
    actual = {f'{path.parent.name}/{path.name}' for path in molecular_paths(root)}
    unknown = actual - set(expected) - previous
    if unknown:
        raise ValueError(f'Unmanaged JSON files in generated directory: {sorted(unknown)}')
    changed = [name for name,payload in expected.items()
               if not expected_paths[name].exists() or expected_paths[name].read_bytes() != payload]
    obsolete = sorted(previous - set(expected))
    if not write and (changed or obsolete):
        raise ValueError('Stale molecular JSON: ' + ', '.join(sorted(changed + obsolete)[:12]) +
                         '. Run python -P scripts/update_molecular_json.py --write.')
    if write:
        for name in changed:
            path = expected_paths[name]
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(expected[name])
        for name in obsolete:
            path = root / repository_path(name)
            if path.exists():
                path.unlink()
    return len(changed), len(obsolete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--write',action='store_true')
    action.add_argument('--check',action='store_true')
    parser.add_argument('--built-site',type=Path,help='CI-only reuse of an immediately preceding full build; check only')
    args = parser.parse_args()
    if args.built_site and args.write:
        parser.error('--write always rebuilds; --built-site is available only with --check')
    with TemporaryDirectory(prefix='questdb-molecular-') as temporary:
        site = args.built_site.resolve() if args.built_site else Path(temporary) / 'site'
        if not args.built_site:
            subprocess.run([sys.executable,str(ROOT/'website/build.py'),'--molecular-export-only','--out',str(site)],check=True,cwd=ROOT)
        expected = expected_documents(ROOT,site)
        changed,obsolete = synchronize(ROOT,expected,args.write)
    print(f'{"Regenerated" if args.write else "Checked"} {len(expected)-1} molecular files; {changed} changed, {obsolete} obsolete.')


if __name__ == '__main__':
    main()
