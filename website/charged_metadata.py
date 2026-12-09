"""Shared, source-backed descriptions of the core-ionization targets."""
import csv
from functools import lru_cache


@lru_cache(maxsize=1)
def core_targets(root):
    with (root / 'charged/core_IPs/gf2_provenance.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 84 or len({row['key'] for row in rows}) != 84:
        raise ValueError('Expected 84 distinct core-IP targets')
    return {row['key']: dict(
        element=row['element'], atomic_shell='1s', orbital_label=row['element']+' 1s',
        source_site=row['site'], mapped_xyz_site=row['matched_xyz_site'],
        hf_orbital_index=int(row['orbital']), assignment_ambiguous=row['assignment_ambiguous']=='True',
        provenance='charged/core_IPs/gf2_provenance.csv', source_key=row['key'],
        atomic_shell_source=dict(publication_doi='10.1021/acs.jctc.6c00713',
                                 location='Core-ionization targets, main article and SI Tables S1–S2'),
    ) for row in rows}
