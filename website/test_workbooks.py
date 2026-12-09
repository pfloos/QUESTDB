"""Regressions for scientifically distinct workbook assignments."""
import unittest
from openpyxl import Workbook
from workbooks import match_rows, primary_rows, symmetry


class WorkbookAssignmentTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
