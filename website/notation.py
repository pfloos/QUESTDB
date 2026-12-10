"""Normalize source notation without guessing unreported state assignments."""
import re

SYMBOLS = {'Σ': 'Sigma', 'Π': 'Pi', 'Δ': 'Delta', 'Φ': 'Phi', 'Γ': 'Gamma'}
TERM = re.compile(r"^(?:(\d+)\s+)?\^\s*(\d+)\s*\\*(Sigma|Pi|Delta|Phi|Gamma|[ΣΠΔΦΓA-Z])"
                  r"(?:_(?:\{([\da-z]+)\}|([\da-z]+)))?\^?([+\-'′″]*)$")


def state_notation(label, multiplicity):
    """Return canonical notation and reported quantum numbers.

    A source occurrence or array root must never be supplied as a symmetry root.
    Fluorescence is a process annotation, not part of an electronic term symbol.
    """
    source = str(label).strip().replace('"', "''")
    term = re.sub(r'\s*\[F\]\s*$', '', source).strip()
    match = TERM.fullmatch(term)
    if match is None:
        raise ValueError(f'Unsupported electronic term: {label!r}')
    root, spin, symbol, braced, bare, superscript = match.groups()
    if int(spin) != multiplicity:
        raise ValueError(f'Source multiplicity disagrees with state: {label!r}/{multiplicity}')
    symbol = SYMBOLS.get(symbol, symbol)
    subscript = braced or bare or ''
    sub = re.fullmatch(r'(\d+)?([gu])?', subscript)
    if sub is None:
        raise ValueError(f'Unsupported symmetry subscript: {label!r}')
    index, inversion = sub.groups()
    superscript = superscript.replace('′', "'").replace('″', "''")
    signs = ''.join(c for c in superscript if c in '+-')
    primes = superscript.count("'")
    if len(signs) > 1 or primes > 2 or (signs and primes):
        raise ValueError(f'Unsupported symmetry superscript: {label!r}')
    symmetry = dict(symbol=symbol, index=int(index) if index else None,
                    inversion=inversion, reflection=signs or None, primes=primes)
    token = ('\\' if len(symbol) > 1 else '') + symbol
    token += ('_' + ('{' + subscript + '}' if len(subscript) > 1 else subscript)) if subscript else ''
    token += '^' + superscript if superscript else ''
    canonical = (root + ' ' if root else '') + '^' + spin + token
    return dict(label=canonical, spatial_symmetry=symmetry,
                symmetry_root=int(root) if root else None)


def transition_character(code):
    """Interpret established source codes; retain uncommon codes for review."""
    code = str(code).strip() if code is not None else None
    result = dict(source_code=code, status='assigned', kind='orbital_transition', components=[])
    if not code or code == 'n.d.':
        return dict(result, status='unreported', kind=None)
    if code == 'dou':
        return dict(result, kind='double_excitation')
    known = {'ppi': (['pi'], ['pi*']), 'npi': (['n'], ['pi*']),
             'spi': (['sigma'], ['pi*']), 'nsi': (['n'], ['sigma*']),
             'psi': (['pi'], ['sigma*']), 'nspi': (['n', 'sigma'], ['pi*']),
             'pis': (['pi'], ['sigma']), 'ns': (['n'], ['sigma'])}
    for component in code.split('/'):
        if component in known:
            initial, final = known[component]
        else:
            rydberg = re.fullmatch(r'([np])([34][spd])', component)
            atomic = re.fullmatch(r'(si|[2345][spd])([345][spd])', component)
            if rydberg:
                initial, final = ['pi' if rydberg[1] == 'p' else 'n'], [rydberg[2]]
            elif atomic:
                initial, final = ['sigma' if atomic[1] == 'si' else atomic[1]], [atomic[2]]
            else:
                return dict(result, status='unresolved', kind=None, components=[])
        result['components'].append(dict(initial_orbitals=initial, final_orbitals=final))
    if len(result['components']) > 1 or any(len(c['initial_orbitals']) > 1 for c in result['components']):
        result['kind'] = 'mixed'
    return result
