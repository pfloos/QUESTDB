"""Protect generated molecular files against stale data and unmanaged edits."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

_spec = importlib.util.spec_from_file_location('molecular_sync',Path(__file__).resolve().parents[1]/'scripts/update_molecular_json.py')
sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync)


def expected(name='water',value=1):
    return {f'MAIN/{name}.json':(json.dumps({'value':value})+'\n').encode(),
            'manifest.json':json.dumps({'files':[f'MAIN/{name}.json']}).encode()}


class MolecularSyncTests(unittest.TestCase):
    def test_unassigned_new_source_rows_cannot_pass_regeneration(self):
        report={key:[] for key in ['unresolved','unmatched_sheets','label_spin_conflicts','unresolved_benchmark_rows']}
        report.update(counts={'linked_states':1534},unresolved_basis_headers=[{'label':'AVT2'}])
        self.assertEqual(sync.validate_assignment_report(report),{'linked_states':1534})
        report['unresolved']=[{'sheet':'New molecule','row':4}]
        with self.assertRaisesRegex(ValueError,'Unresolved source assignments'):
            sync.validate_assignment_report(report)

    def test_roundtrip_is_stable_and_changed_values_fail_freshness(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)
            self.assertEqual(sync.synchronize(path,expected(),True),(2,0))
            self.assertEqual(sync.synchronize(path,expected(),False),(0,0))
            self.assertEqual(sync.synchronize(path,expected(),True),(0,0))
            with self.assertRaisesRegex(ValueError,'Stale molecular'):
                sync.synchronize(path,expected(value=2),False)
            self.assertEqual(sync.synchronize(path,expected(value=2),True),(1,0))

    def test_rename_removes_only_managed_obsolete_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)
            sync.synchronize(path,expected(),True)
            sync.synchronize(path,expected('ammonia'),True)
            self.assertFalse((path/'data/json/MAIN/water.json').exists())
            self.assertTrue((path/'data/json/MAIN/ammonia.json').exists())
            extra=path/'data/json/MAIN/private.json';extra.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Unmanaged JSON'):
                sync.synchronize(path,expected('ammonia'),True)
            self.assertTrue(extra.exists())

    def test_charged_files_are_created_and_removed_in_the_charged_collection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            documents = expected()
            key = "core_IPs/carbon_monoxide.json"
            documents[key] = b'{}'
            documents["manifest.json"] = json.dumps({"files": ["MAIN/water.json", key]}).encode()
            self.assertEqual(sync.synchronize(root, documents, True), (3, 0))
            core_file = root / "charged" / key
            self.assertTrue(core_file.is_file())
            provenance = root / "charged/core_IPs/geometries/review.json"
            provenance.parent.mkdir()
            provenance.write_text("{}")
            self.assertEqual(sync.synchronize(root, expected(), True), (1, 1))
            self.assertFalse(core_file.exists())
            self.assertTrue(provenance.exists())

    def test_archive_paths_cannot_escape_collection(self):
        for name in ['../water.json','MAIN/../../water.json','/MAIN/water.json','MAIN/../water.json','unknown/water.json','MAIN/.json']:
            with self.subTest(name=name),self.assertRaises(ValueError):
                sync.valid_document_path(name)
        self.assertEqual(str(sync.valid_document_path('RAD/CH2O+.json')),'RAD/CH2O+.json')


if __name__=='__main__':
    unittest.main()
