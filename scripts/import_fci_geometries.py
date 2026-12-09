"""Import the original FCI property geometries and HF energies from SI .s001.

Usage: python -P scripts/import_fci_geometries.py ct2c01111_si_001.txt
Coordinate equivalence uses element-resolved interatomic-distance fingerprints.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from structured import basis_name
from geometry_matching import annotate_geometries


def import_text(path):
    text = path.read_text()
    if 'All the geometries are given in Angstrom.' not in text or 'All the energies are given in Hartree.' not in text:
        raise ValueError('Source units changed')
    geometries = []
    sections = re.split(r'^\* ([^\n]+)\n', text, flags=re.M)
    for formula, body in zip(sections[1::2], sections[2::2]):
        energies = []
        for basis, value in re.findall(r'\|\s*([^|]+?)\s*\|\s*(-?\d+\.\d+)\s*\|', body):
            energies.append(dict(observable='total_energy', method='HF', basis=basis_name(basis),
                                 value=float(value), printed_value=value, unit='hartree'))
        coordinates = body.split('** Geometry', 1)[1]
        atoms = []
        for line in coordinates.splitlines():
            if not line.strip():
                continue
            element, *values = line.split()
            if not re.fullmatch(r'[A-Z][a-z]?', element) or len(values) != 3:
                raise ValueError(f'Unexpected atom in {formula}: {line}')
            atoms.append(dict(element=element, coordinates=list(map(float, values))))
        geometry = dict(id=f'fci2023-{formula}-geometry', molecule=formula, label='GS', coordinate_unit='angstrom',
                        optimization_level='CC3(full)/aug-cc-pVTZ', atoms=atoms, hf_energies=energies)
        geometries.append(geometry)
    if len(geometries) != 11 or sum(len(g['hf_energies']) for g in geometries) != 34:
        raise ValueError('Expected 11 geometries and 34 HF energies')
    annotate_geometries(ROOT, geometries)
    return dict(schema_version=2, source=dict(publication_doi='10.1021/acs.jctc.2c01111',
                supplement_doi='10.1021/acs.jctc.2c01111.s001',
                download_url='https://ndownloader.figshare.com/files/38638531',
                sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                geometry_comparison='Element-resolved interatomic-distance fingerprints, tolerance 1e-5 angstrom',
                geometries=geometries)


if __name__ == '__main__':
    data = import_text(Path(sys.argv[1]))
    (ROOT / 'data/properties/fci-geometries.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print('Imported 11 source geometries, 34 HF energies, and',
          sum('canonical_geometry_id' in g for g in data['geometries']), 'unique canonical geometry matches.')
