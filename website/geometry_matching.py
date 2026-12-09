"""Compare source geometries with the canonical neutral geometry registry."""
from collections import Counter
import json
import math

BOHR_TO_ANGSTROM = 0.529177210903  # CODATA 2018


def fingerprint(atoms, factor=1):
    return sorted((atom['element'], tuple(sorted((other['element'], factor * math.dist(atom['coordinates'], other['coordinates']))
                  for other in atoms))) for atom in atoms)


def annotate_geometries(root, geometries):
    registry = json.loads((root / 'geometries/registry.json').read_text())
    if registry['units'] != 'angstrom':
        raise ValueError('Canonical geometry units changed')
    compositions = {tuple(sorted(Counter(a['element'] for a in g['atoms']).items())) for g in geometries}
    canonical = []
    for identifier, entry in registry['geometries'].items():
        if 'texLine' not in entry and not entry.get('source', {}).get('property_geometry_id'):
            continue
        lines = (root / entry['xyz']).read_text().splitlines()
        atoms = [dict(element=line.split()[0], coordinates=list(map(float, line.split()[1:4])))
                 for line in lines[2:2 + int(lines[0])]]
        composition = tuple(sorted(Counter(a['element'] for a in atoms).items()))
        if composition in compositions:
            canonical.append((identifier, entry, composition, fingerprint(atoms)))
    for geometry in geometries:
        for field in ['canonical_geometry_id', 'molecule_id', 'canonical_distance_fingerprint_max_error_angstrom', 'canonical_geometry_candidates']:
            geometry.pop(field, None)
        factor = BOHR_TO_ANGSTROM if geometry['coordinate_unit'] == 'bohr' else 1
        signature = fingerprint(geometry['atoms'], factor)
        composition = tuple(sorted(Counter(a['element'] for a in geometry['atoms']).items()))
        matches = []
        for identifier, entry, elements, reference in canonical:
            if elements != composition:
                continue
            error = max(abs(a[1] - b[1]) for row, other in zip(signature, reference)
                        for a, b in zip(row[1], other[1]))
            if error < 1e-5:
                matches.append((identifier, entry['species'], error))
        if len(matches) == 1:
            identifier, species, error = matches[0]
            geometry.update(canonical_geometry_id=identifier, molecule_id=species,
                            canonical_distance_fingerprint_max_error_angstrom=error)
        else:
            geometry['canonical_geometry_candidates'] = [identifier for identifier, _, _ in matches]
    return geometries
