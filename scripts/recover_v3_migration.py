"""One-time migration of the validated v2 molecular records, with exact verification."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from jsonschema import Draft202012Validator
from molecular_data import molecular_paths
from molecular_v3 import to_v3, to_v2, readable_json, canonical_key


def main():
    registry = json.loads((ROOT / 'geometries/registry.json').read_text())['geometries']
    schema = json.loads((ROOT / 'data/schema/molecule-v3.schema.json').read_text())
    validator = Draft202012Validator(schema)
    paths = list(molecular_paths(ROOT))
    assert len(paths) == 277, len(paths)
    verify = '--verify' in sys.argv
    for path in paths:
        if verify:
            old = json.loads(subprocess.check_output(['git', 'show', 'HEAD:' + path.relative_to(ROOT).as_posix()], cwd=ROOT))
            new = json.loads(path.read_text())
        else:
            old = json.loads(path.read_text())
            new = json.loads(readable_json(to_v3(old, registry)))
        validator.validate(new)
        assert canonical_key(old) == canonical_key(to_v2(new)), f'Lossy v3 conversion: {path}'
        if not verify:
            path.write_text(readable_json(new) + '\n', encoding='utf-8')
    print(f'Exact scientific round-trip equality across {len(paths)} molecular documents.')


if __name__ == '__main__':
    main()
