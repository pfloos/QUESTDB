"""Regressions for scientifically distinct workbook assignments."""
import unittest
from pathlib import Path
from openpyxl import Workbook, load_workbook
from workbooks import match_rows, primary_rows, row_measurements, symmetry, inline_ccsdt3_measurements
from structured import basis_name, split_level
from detailed import combined_value


class WorkbookAssignmentTests(unittest.TestCase):
    def test_inline_ccsdt3_source_values_and_basis(self):
        root = Path(__file__).resolve().parents[1]
        path = "data/xlsx/QUEST-Main.xlsx"
        workbook = load_workbook(root / path, data_only=True)
        expected = {
            "Dimethylaminobenzonitrile": [(6, 5.002, 4.910), (8, 4.235, 4.184), (9, 4.992, 4.845)],
            "Nitroaniline": [(5, 4.462, 4.428)],
            "Nitrobenzene": [(7, 5.468, 5.426)],
            "Nitropyridine N-oxide": [(7, 4.165, 4.100)],
        }
        try:
            for name, records in expected.items():
                sheet = workbook[name]
                for number, first, second in records:
                    row = dict(source=dict(sheet=name, row=number, label=sheet[f"B{number}"].value))
                    items = inline_ccsdt3_measurements(sheet, row, path)
                    self.assertEqual([item["value"] for item in items], [first, second])
                    self.assertEqual([item["method"] for item in items], ["CCSDT-3"] * 2)
                    self.assertEqual([item["basis"] for item in items],
                                     ["aug-cc-pVDZ" if name == "Nitrobenzene" else "6-31+G*", "aug-cc-pVTZ"])
                    for item in items:
                        src = item["source"]
                        self.assertEqual(sheet[src["method_header_cell"]].value, src["method_header"])
                    self.assertEqual(inline_ccsdt3_measurements(sheet, row, "other.xlsx"), [])
        finally:
            workbook.close()

    def test_double_excitation_row_basis_review(self):
        root = Path(__file__).resolve().parents[1]
        path = "data/xlsx/QUEST-Main.xlsx"
        workbook = load_workbook(root / path, data_only=True)
        try:
            sheet = workbook["Ethylene"]
            row = dict(source=dict(row=7, sheet=sheet.title, label=sheet["B7"].value), component=None)
            levels = {c: (*split_level(sheet.cell(3,c).value),False) for c in (21,22,23)}
            items = row_measurements(sheet, row, levels, 4, 11, path)
            self.assertEqual([(i["method"],i["basis"],i["value"],i["uncertainty"]) for i in items],
                             [("CIPSI","6-31+G*",13.387,0.003),
                              ("CIPSI","aug-cc-pVDZ",13.068,0.010),
                              ("CIPSI","aug-cc-pVTZ",12.898,0.029)])
            self.assertEqual([i["source"]["method_header"] for i in items],
                             ["CIPSI/AVDZ","CIPSI/AVTZ",None])
            self.assertTrue(all(i["source"]["reviewed_publication_doi"]=="10.1021/acs.jctc.4c00410" for i in items))
            sheet = workbook["Benzoquinone"]
            row = dict(source=dict(row=6,sheet=sheet.title,label=sheet["B6"].value),component=None)
            item, = row_measurements(sheet,row,{},4,23,path)
            self.assertEqual((item["method"],item["basis"],item["value"]),("PC-NEVPT2","aug-cc-pVTZ",4.566))
            self.assertEqual((item["source"]["cell"],item["source"]["method_header_cell"]),("R6","S6"))
        finally:
            workbook.close()

    def test_linear_symmetry_keeps_sign_and_parity(self):
        self.assertEqual(symmetry(r"^3\Sigma_u^-"), symmetry("Sigma^-_u (Val)"))
        self.assertNotEqual(symmetry(r"^3\Sigma_g^+"), symmetry("Sigma_g^- (Val)"))
        self.assertEqual(symmetry("A\" (Val)"), symmetry("^2A''"))

    def test_geometry_label_does_not_select_another_molecule(self):
        sheet = Workbook().active
        sheet.cell(3, 4, "CC3/AVTZ")
        sheet.cell(3, 5, "TBE/AVTZ")
        for column, value in enumerate(["C2h", "Singlet", "Ag (Val)", 2.0, 2.001], 1):
            sheet.cell(4, column, value)
        rows, _, _, _ = primary_rows(sheet, "MAIN", {"c2h": {"ethynyl"}}, {"pentalene"})
        self.assertEqual(rows[0]["molecule_ids"], {"pentalene"})
        self.assertEqual(rows[0]["source"]["geometry_or_species_label"], "C2h")

    def test_combined_species_and_later_benchmark_boundary(self):
        sheet = Workbook().active
        sheet.cell(3, 4, "CC3/AVTZ")
        sheet.cell(3, 5, "TBE/AVTZ")
        for number, line in enumerate([
            ["Carbon dimer", "Singlet", "Pi_u (Val)", 1.2, 1.225],
            ["Carbon trimer", "Singlet", "Pi_u (Val)", 3.2, 3.145],
            [None, "AVTZ"],
            ["Carbon dimer", "Singlet", "Pi_u (Val)", 1.3, 1.7],
        ], 4):
            for column, value in enumerate(line, 1):
                sheet.cell(number, column, value)
        rows, _, _, end = primary_rows(sheet, "MAIN", {"carbondimer": {"c2"}, "carbontrimer": {"c3"}}, set())
        self.assertEqual(end, 6)
        self.assertEqual([r["molecule_ids"] for r in rows], [{"c2"}, {"c3"}])

    def test_fluorescence_and_planar_labels(self):
        sheet = Workbook().active
        sheet.cell(3, 3, "CC3/AVTZ")
        sheet.cell(3, 4, "TBE/AVTZ")
        for number, line in enumerate([
            ["Singlet/Planar", "A1 (Val)", 4.0, 4.01],
            ["Singlet [F]", "A1 (Val)", 3.0, 3.01],
        ], 4):
            for column, value in enumerate(line, 1):
                sheet.cell(number, column, value)
        rows, _, _, _ = primary_rows(sheet, "MAIN", {}, {"molecule"})
        self.assertEqual([r["spin"] for r in rows], [1, 1])
        self.assertEqual([r["fluorescence"] for r in rows], [False, True])

    def test_component_match_requires_independent_cc3_agreement(self):
        sheet = Workbook().active
        sheet.cell(5, 3, 3.7)
        sheet.cell(6, 3, 3.8)
        sources = [dict(source={"row": number}, molecule_ids={"con"}, spin=2,
                        fluorescence=False, label=f"Pi [{component}] (Val)", anchors=[energy])
                   for number, component, energy in [(5, 1, 3.516), (6, 2, 3.483)]]
        candidate = dict(moleculeId="con", spin=2, fluorescence=False,
                         state=r"^2\Pi", energy=3.5, fields={"RO-CC3": 3.75})
        levels = {3: ("RO-CC3", "aug-cc-pVTZ", False)}
        self.assertEqual(len(match_rows(sources, [candidate], "RAD", sheet, levels)[0]), 1)
        sheet.cell(6, 3, 4.0)
        self.assertEqual(match_rows(sources, [candidate], "RAD", sheet, levels)[0], [])

    def test_numeric_diagnostic_is_not_an_excitation_energy(self):
        sheet = Workbook().active
        sheet.cell(3, 3, "ADC(3)/AVTZ")
        sheet.cell(3, 4, "ADC(3)/AVTZ")
        sheet.cell(4, 3, "<r2>=167")
        sheet.cell(4, 4, 0)
        row = dict(source=dict(row=4, sheet="Example"), component=None)
        levels = {3: ("ADC(3)", "aug-cc-pVTZ", False), 4: ("ADC(3)", "aug-cc-pVTZ", False)}
        items = row_measurements(sheet, row, levels, 4, 5, "source.xlsx")
        self.assertEqual([item["observable"] for item in items], ["spatial_extent", "source_diagnostic"])
        self.assertEqual(items[1]["value"], 0)

    def test_adc_average_uses_parents_before_decimal_rounding(self):
        sheet = Workbook().active
        for column, heading, value in [(3, "ADC(2)", 6.837), (4, "ADC(3)", 3.162), (5, "ADC(2.5)", 4.999499999999999)]:
            sheet.cell(3, column, heading)
            sheet.cell(4, column, value)
        levels = {c: (sheet.cell(3, c).value, "aug-cc-pVTZ", False) for c in [3, 4, 5]}
        row = dict(source=dict(row=4, sheet="Example"), component=None)
        item = row_measurements(sheet, row, levels, 4, 5, "source.xlsx")[-1]
        self.assertEqual(item["printed_value"], "5.000")
        self.assertEqual(item["source"]["original"], 4.999499999999999)
        self.assertEqual(basis_name("ADZ"), "aug-cc-pVDZ")

    def test_reviewed_label_aliases_keep_workbook_provenance(self):
        sheet = Workbook().active
        headers = ["CASPT2 (NOIPEA)/AVTZ", "CASPT3 NOIPEA/AVTZ",
                   "CC3/6-31+G(d", "CC3/6-31+G(s)"]
        for column, heading in enumerate(headers, 3):
            sheet.cell(3, column, heading)
            sheet.cell(4, column, 5.678)
        levels = {column: (*split_level(heading), False) for column, heading in enumerate(headers, 3)}
        row = dict(source=dict(row=4, sheet="Example"), component=None)
        items = row_measurements(sheet, row, levels, 4, 5, "source.xlsx")
        self.assertEqual([(item["method"], item["basis"]) for item in items], [
            ("CASPT2 (No IPEA)", "aug-cc-pVTZ"), ("CASPT3 (No IPEA)", "aug-cc-pVTZ"),
            ("CC3", "6-31+G*"), ("CC3", None)])
        self.assertEqual([item["source"]["method_header"] for item in items], headers)
        self.assertEqual(items[-1]["basis_status"], "unresolved")

    def test_reviewed_vqz_headers_follow_the_repository_workbook_formulas(self):
        path = "data/xlsx/QUEST-Main.xlsx"
        root = Path(__file__).resolve().parents[1]
        workbook = load_workbook(root / path, read_only=True)
        for name in ("HPO", "HPS", "HSiF"):
            sheet = workbook[name]
            self.assertEqual([sheet[cell].value for cell in ["X4", "W3", "F3", "E3"]],
                             ["=W4+F4-E4", "TBE/AVTZ", "CC3/AVQZ", "CC3/AVTZ"])
        workbook.close()
        sheet = Workbook().active
        sheet.title = "HPO"
        sheet["X3"] = "TBE/VQZ"
        sheet["X4"] = 2.472
        row = dict(source=dict(row=4, sheet="HPO"), component=None)
        levels = {24: (*split_level("TBE/VQZ"), False)}
        item, = row_measurements(sheet, row, levels, 4, 5, path)
        self.assertEqual((item["method"], item["basis"], item["basis_source_label"]),
                         ("TBE", "aug-cc-pVQZ", "VQZ"))
        self.assertNotIn("basis_status", item)
        other, = row_measurements(sheet, row, levels, 4, 5, "other.xlsx")
        self.assertIsNone(other["basis"])

    def test_reviewed_pople_headers_preserve_workbook_values(self):
        root = Path(__file__).resolve().parents[1]
        cases = {
            "QUEST-Main.xlsx": [
                ("HNC", "T3", "CCSDTQP/6-31+G©", "6-31+G*", 8.354),
                ("Nitroxyl", "Q3", "CCSDTQ/6-31+G()", "6-31+G*", 1.799),
            ],
            "QUEST-Chrom.xlsx": [
                ("Naphthalimide", "C3", "CCSD/6-31+G(s)", "6-31+G*", 4.261),
                ("Indacene", "D3", "CCSD/6-31+G(s)", "6-31+G*", 1.963),
            ],
        }
        for book, entries in cases.items():
            path = f"data/xlsx/{book}"
            workbook = load_workbook(root / path, data_only=True)
            try:
                for name, cell, heading, basis, energy in entries:
                    with self.subTest(sheet=name):
                        sheet = workbook[name]
                        header = sheet[cell]
                        self.assertEqual(header.value, heading)
                        levels = {header.column: (*split_level(heading), False)}
                        row = dict(source=dict(row=4, sheet=name), component=None)
                        item, = row_measurements(sheet, row, levels, 4, 5, path)
                        self.assertEqual(item["basis"], basis)
                        self.assertEqual(item["value"], energy)
                        self.assertEqual(item["source"]["method_header"], heading)
                        self.assertEqual(item.get("basis_status"), "unresolved" if basis is None else None)
            finally:
                workbook.close()

    def test_energy_comparison_requires_complete_components(self):
        first = dict(value=3.516, component="1", source={"cell": "L5"})
        second = dict(value=3.483, component="2", source={"cell": "L6"})
        self.assertIsNone(combined_value([first]))
        mean = combined_value([first, second])
        self.assertAlmostEqual(mean["energy"], 3.4995)
        self.assertEqual(len(mean["source"]), 2)
        self.assertIsNone(combined_value([first, dict(first, value=4.0), second]))


if __name__ == "__main__":
    unittest.main()
