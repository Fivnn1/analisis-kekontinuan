"""Unit tests for math_engine.py (Quiz 3 Matdas — Kasus C, Free-Form Functions)."""

from __future__ import annotations

import math
import unittest

from math_engine import (
    PRESET_BY_ID,
    PRESETS,
    PiecewiseParams,
    analyze_continuity,
    analyze_piecewise,
    build_approach_table,
    build_root_expression_text,
    evaluate_piecewise,
    export_report_csv,
    export_report_txt,
    format_left_expression,
    format_number,
    format_pretty_html,
    format_right_expression,
    generate_plot_data,
    generate_plot_data_from_trees,
    parse_function_expression,
    parse_math_expression,
    validate_raw_params,
    verify_preset,
)


class TestMandatoryPresets(unittest.TestCase):
    """Verify all 6 presets pass 100%."""

    def test_all_presets_verify_true(self) -> None:
        self.assertEqual(len(PRESETS), 6)
        for preset in PRESETS:
            with self.subTest(preset=preset.id):
                check = verify_preset(preset)
                self.assertTrue(check["passed"], f"Preset {preset.id} failed verification")

    def test_preset_1_continuous_a2(self) -> None:
        res = analyze_continuity(PRESET_BY_ID["preset_1"].params)
        self.assertEqual(res.f_a, 3.0)
        self.assertEqual(res.left_limit, 3.0)
        self.assertEqual(res.right_limit, 3.0)
        self.assertTrue(res.is_continuous)
        self.assertTrue(res.criteria.is_defined)
        self.assertTrue(res.criteria.limits_equal)
        self.assertTrue(res.criteria.equals_value)
        self.assertEqual(res.jump_size, 0.0)
        self.assertEqual(res.status_label, "Kontinu")

    def test_preset_6_cubic_continuous_at_minus2(self) -> None:
        res, _ = analyze_piecewise("(x + 4)^3", "8", "-2")
        self.assertIsNotNone(res)
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.f_a, 8.0)
        self.assertEqual(res.left_limit, 8.0)
        self.assertEqual(res.right_limit, 8.0)
        self.assertIn(r"\begin{cases}", res.piecewise_latex)
        self.assertIn(r"\text{jika } x < -2", res.piecewise_latex)
        self.assertIn(r"(x + 4)^{3}", res.piecewise_latex)


class TestFreeFormFunctionsAndLimits(unittest.TestCase):
    """Verify arbitrary polynomials, roots with x, trig, abs, holes, and asymptotes."""

    def test_arbitrary_polynomials_and_cubic(self) -> None:
        res, parsed = analyze_piecewise("3x^2 + 16", "(x + 5)^3", "-1")
        self.assertIsNotNone(res)
        self.assertTrue(all(p.error is None for p in parsed.values()))
        # Left at -1: 3(-1)^2 + 16 = 19; Right at -1: (-1 + 5)^3 = 64
        self.assertEqual(res.left_limit, 19.0)
        self.assertEqual(res.f_a, 64.0)
        self.assertFalse(res.is_continuous)
        self.assertEqual(res.jump_size, 45.0)
        self.assertIn(r"3x^{2} + 16", res.left_latex)
        self.assertIn(r"(x + 5)^{3}", res.right_latex)

    def test_radical_functions_with_variable_x(self) -> None:
        res, _ = analyze_piecewise("√(x + 2)", "x", "2")
        self.assertIsNotNone(res)
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.left_limit, 2.0)
        self.assertEqual(res.f_a, 2.0)
        self.assertEqual(res.left_latex, r"\sqrt{x + 2}")

        res_nth, _ = analyze_piecewise("2∛(x + 1)", "⁴√(x + 14) + 2", "7")
        self.assertIsNotNone(res_nth)
        # Left at 7: 2*cbrt(8) = 4; Right at 7: 4th_root(21) + 2 != 4
        self.assertEqual(res_nth.left_limit, 4.0)
        self.assertFalse(res_nth.is_continuous)
        self.assertIn(r"2\sqrt[3]{x + 1}", res_nth.left_latex)
        self.assertIn(r"\sqrt[4]{x + 14}", res_nth.right_latex)

    def test_symbolic_sqrt3_no_decimal_in_formula(self) -> None:
        res, _ = analyze_piecewise("sqrt(3)x + 1", "x^2 - 1", "2")
        self.assertIsNotNone(res)
        self.assertEqual(res.left_plain, "√3x + 1")
        self.assertEqual(res.left_latex, r"\sqrt{3}x + 1")
        self.assertNotIn("1.732", res.left_plain)
        self.assertNotIn("1.732", res.piecewise_latex)

    def test_abs_and_trig_and_removable_hole(self) -> None:
        res_abs, _ = analyze_piecewise("|x - 2|", "0", "2")
        self.assertIsNotNone(res_abs)
        self.assertTrue(res_abs.is_continuous)
        self.assertEqual(res_abs.left_limit, 0.0)

        res_hole, _ = analyze_piecewise("(x^2 - 4)/(x - 2)", "4", "2")
        self.assertIsNotNone(res_hole)
        self.assertTrue(res_hole.is_continuous)
        self.assertEqual(res_hole.left_limit, 4.0)
        self.assertEqual(res_hole.f_a, 4.0)

    def test_asymptote_and_out_of_domain_handled_gracefully(self) -> None:
        res_asym, _ = analyze_piecewise("1/(x - 2)", "5", "2")
        self.assertIsNotNone(res_asym)
        self.assertFalse(res_asym.is_continuous)
        self.assertIsNone(res_asym.left_limit)

        res_dom, _ = analyze_piecewise("√(x - 2)", "0", "2")
        self.assertIsNotNone(res_dom)
        self.assertFalse(res_dom.is_continuous)
        self.assertIsNone(res_dom.left_limit)
        self.assertEqual(res_dom.f_a, 0.0)

    def test_exp_not_broken_by_implicit_multiplication(self) -> None:
        parsed = parse_function_expression("2exp(x) + sin(x)")
        self.assertIsNone(parsed.error)
        self.assertIsNotNone(parsed.ast_tree)
        res, _ = analyze_piecewise("2exp(x)", "2", "0")
        self.assertIsNotNone(res)
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.left_limit, 2.0)

    def test_invalid_and_unsafe_expressions(self) -> None:
        for bad in ["", "   ", "y + 1", "__import__('os')", "sqrt(-4)", "1/0"]:
            with self.subTest(bad=bad):
                p = parse_function_expression(bad)
                self.assertIsNotNone(p.error)

        # Titik a must reject variable x
        a_bad = parse_math_expression("x + 1")
        self.assertIsNotNone(a_bad.error)


class TestApproachTableAndHelpers(unittest.TestCase):
    """Verify approach table, root builder helper, plot data, and exports."""

    def test_approach_table_7_rows_with_center_preset1(self) -> None:
        params = PRESET_BY_ID["preset_1"].params
        assert params is not None
        rows = build_approach_table(params, include_center=True)
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[3].side_key, "center")
        self.assertEqual(rows[3].fx_formatted, "3")

    def test_approach_table_6_rows_without_center(self) -> None:
        params = PRESET_BY_ID["preset_1"].params
        assert params is not None
        rows = build_approach_table(params, include_center=False)
        self.assertEqual(len(rows), 6)

    def test_evaluate_piecewise_at_boundary_uses_right_branch(self) -> None:
        params = PRESET_BY_ID["preset_3"].params
        assert params is not None
        self.assertTrue(math.isclose(evaluate_piecewise(0.9999, params), 0.9999, abs_tol=1e-9))
        self.assertTrue(math.isclose(evaluate_piecewise(1.0, params), 3.0, abs_tol=1e-9))

    def test_build_root_expression_text_with_variables_and_numbers(self) -> None:
        self.assertEqual(build_root_expression_text(1, 2, "x + 2"), "√(x + 2)")
        self.assertEqual(build_root_expression_text(2, 3, "x + 1"), "2∛(x + 1)")
        self.assertEqual(build_root_expression_text(1, 4, "16"), "⁴√16")
        self.assertEqual(build_root_expression_text(-1, 2, 3), "-√3")
        self.assertIsNone(parse_function_expression(build_root_expression_text(2, 4, "x + 14")).error)

    def test_legacy_formatters_and_exports(self) -> None:
        self.assertEqual(format_left_expression(1.0, 1.0, latex=True), "x + 1")
        self.assertEqual(format_right_expression(0.0, -1.0, 2.0, latex=True), "-x + 2")
        self.assertEqual(format_pretty_html("x² - 1"), "<i>x</i><sup>2</sup> &minus; 1")
        self.assertEqual(format_number(-0.0), "0")

        params, _ = validate_raw_params(
            {"p": "√2", "q": "0", "r": "1", "s": "0", "t": "0", "a": "√2"}
        )
        self.assertIsNotNone(params)

        res, _ = analyze_piecewise("3x - 1", "2x + 1", "0")
        assert res is not None and res.left_tree is not None and res.right_tree is not None
        plot_data = generate_plot_data_from_trees(res.left_tree, res.right_tree, 0.0)
        self.assertEqual(len(plot_data["x_left"]), 300)
        self.assertEqual(len(plot_data["x_right"]), 300)
        legacy_plot = generate_plot_data(PiecewiseParams(3, -1, 0, 2, 1, 0))
        self.assertEqual(len(legacy_plot["x_left"]), 240)

        self.assertIn("Tidak Kontinu", export_report_csv(res))
        self.assertIn("Laporan Kekontinuan Fungsi Potongan", export_report_txt(res))


class TestIndeterminateLimitSteps(unittest.TestCase):
    """Verify factoring, conjugate multiplication, c/0 asymptotes, and step formatting."""

    def test_factoring_basic_hole(self) -> None:
        res, _ = analyze_piecewise("(x^2 - 4)/(x - 2)", "4", "2")
        assert res is not None
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.left_limit, 4.0)
        left_step = res.step_items[1]
        self.assertEqual(left_step["method_label"], "Pemfaktoran")
        self.assertIn(r"\frac{0}{0}", left_step["latex"])
        self.assertIn(r"\left(x - 2\right)", left_step["latex"])
        self.assertIn(r"\left(x + 2\right)", left_step["latex"])
        self.assertNotIn(r"\frac{2^{2} - 4}{2 - 2} = 4", left_step["latex"])

    def test_factoring_quadratic_cubic_and_den_quadratic(self) -> None:
        cases = [
            ("(x^2 - 5x + 6)/(x - 2)", "2", -1.0),
            ("(x^3 - 8)/(x - 2)", "2", 12.0),
            ("(x^2 + x - 6)/(x^2 - 4)", "2", 1.25),
            ("(x - 3)/(x^2 - 9)", "3", 1.0 / 6.0),
        ]
        for expr, a_str, expected in cases:
            with self.subTest(expr=expr):
                res, _ = analyze_piecewise(expr, "0", a_str)
                assert res is not None
                self.assertIsNotNone(res.left_limit)
                assert res.left_limit is not None
                self.assertTrue(math.isclose(res.left_limit, expected, rel_tol=1e-9, abs_tol=1e-9))
                self.assertEqual(res.step_items[1]["method_label"], "Pemfaktoran")
                self.assertIn(r"\frac{0}{0}", res.step_items[1]["latex"])

    def test_conjugate_numerator(self) -> None:
        res, _ = analyze_piecewise("(√(x + 2) - 2)/(x - 2)", "0.25", "2")
        assert res is not None
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.left_limit, 0.25)
        left_step = res.step_items[1]
        self.assertEqual(left_step["method_label"], "Kali sekawan")
        self.assertIn(r"\frac{0}{0}", left_step["latex"])
        self.assertIn(r"\sqrt{x + 2} + 2", left_step["latex"])

        res2, _ = analyze_piecewise("(√x - 2)/(x - 4)", "0.25", "4")
        assert res2 is not None
        self.assertEqual(res2.left_limit, 0.25)
        self.assertEqual(res2.step_items[1]["method_label"], "Kali sekawan")

        res3, _ = analyze_piecewise("(√(x + 5) - √(2x + 3))/(x - 2)", "0", "2")
        assert res3 is not None
        assert res3.left_limit is not None
        self.assertTrue(math.isclose(res3.left_limit, -1.0 / (2.0 * math.sqrt(7.0)), rel_tol=1e-9))
        self.assertEqual(res3.step_items[1]["method_label"], "Kali sekawan")

    def test_conjugate_denominator(self) -> None:
        res, _ = analyze_piecewise("(x - 2)/(√(x + 2) - 2)", "4", "2")
        assert res is not None
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.left_limit, 4.0)
        self.assertEqual(res.step_items[1]["method_label"], "Kali sekawan")
        self.assertIn(r"\sqrt{x + 2} + 2", res.step_items[1]["latex"])

    def test_conjugate_plus_factoring(self) -> None:
        res, _ = analyze_piecewise("(√(x + 2) - 2)/(x^2 - 4)", "0.0625", "2")
        assert res is not None
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.left_limit, 0.0625)
        left_step = res.step_items[1]
        self.assertEqual(left_step["method_label"], "Kali sekawan & Pemfaktoran")
        self.assertIn(r"\left(x - 2\right) \left(x + 2\right)", left_step["latex"])

    def test_double_conjugate(self) -> None:
        res, _ = analyze_piecewise("(√(x + 2) - 2)/(√(x + 7) - 3)", "1.5", "2")
        assert res is not None
        self.assertTrue(res.is_continuous)
        self.assertEqual(res.left_limit, 1.5)
        left_step = res.step_items[1]
        self.assertEqual(left_step["method_label"], "Kali sekawan")
        self.assertIn(r"\sqrt{x + 2} + 2", left_step["latex"])
        self.assertIn(r"\sqrt{x + 7} + 3", left_step["latex"])

    def test_right_branch_hole_and_asymptote(self) -> None:
        res_hole, _ = analyze_piecewise("4", "(x^2 - 4)/(x - 2)", "2")
        assert res_hole is not None
        self.assertIsNone(res_hole.f_a)
        self.assertEqual(res_hole.right_limit, 4.0)
        self.assertFalse(res_hole.is_continuous)
        self.assertEqual(res_hole.step_items[0]["method_label"], "Tak terdefinisi")
        self.assertEqual(res_hole.step_items[2]["method_label"], "Pemfaktoran")

        res_asym, _ = analyze_piecewise("1/(x - 2)", "5", "2")
        assert res_asym is not None
        self.assertIsNone(res_asym.left_limit)
        self.assertEqual(res_asym.step_items[1]["method_label"], "Asimtot tegak")
        self.assertIn(r"\frac{1}{0}", res_asym.step_items[1]["latex"])

    def test_normal_function_keeps_direct_substitution(self) -> None:
        res, _ = analyze_piecewise("x + 1", "x^2 - 1", "2")
        assert res is not None
        self.assertEqual(res.step_items[1]["method_label"], "Substitusi langsung")
        self.assertEqual(res.step_items[2]["method_label"], "Substitusi langsung")


if __name__ == "__main__":
    unittest.main()
