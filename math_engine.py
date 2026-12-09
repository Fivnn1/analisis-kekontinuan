"""Mathematical engine for Quiz 3 Matdas — Kasus C: Kekontinuan Fungsi Potongan."""

from __future__ import annotations

import ast
import csv
import html as html_lib
import io
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import sympy as sp
except ImportError:  # pragma: no cover - optional fallback when sympy is absent
    sp = None

TOL_REL = 1e-9
TOL_ABS = 1e-9
_MAX_EXPONENT = 100.0
_PLAIN_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:[.,]\d*)?|\.\d+)$")
_SUP_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_ASCII_TO_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


@dataclass(frozen=True)
class PiecewiseParams:
    """Legacy fixed-coefficient parameters (kept for unit compatibility)."""

    p: float
    q: float
    r: float
    s: float
    t: float
    a: float


@dataclass(frozen=True)
class PiecewiseSpec:
    """Free-form piecewise specification: f1(x) for x < a, f2(x) for x >= a."""

    left_expr: str
    right_expr: str
    a_expr: str


@dataclass(frozen=True)
class ParsedParam:
    """Parsed expression or constant result from user input."""

    raw: str
    value: float | None
    error: str | None
    is_expression: bool = False
    display_text: str = ""
    display_latex: str = ""
    abs_text: str = ""
    abs_latex: str = ""
    is_compound: bool = False
    is_leading_negative: bool = False
    ast_tree: ast.Expression | None = None
    allow_x: bool = False


@dataclass(frozen=True)
class ApproachRow:
    """Single row in the neighborhood approach table around x = a."""

    side: str
    side_key: str
    side_label: str
    delta_label: str
    x: float
    fx: float | None
    x_formatted: str
    fx_formatted: str
    rule_label: str


@dataclass(frozen=True)
class ContinuityCriteria:
    """Three formal continuity criteria at x = a."""

    is_defined: bool
    limits_equal: bool
    equals_value: bool


@dataclass(frozen=True)
class ContinuityResult:
    """Complete mathematical analysis result for a piecewise function at x = a."""

    a_value: float
    f_a: float | None
    left_limit: float | None
    right_limit: float | None
    is_continuous: bool
    criteria: ContinuityCriteria
    jump_size: float | None
    status_label: str
    reason: str
    left_latex: str
    right_latex: str
    left_plain: str
    right_plain: str
    piecewise_latex: str
    compact_formula_latex: str
    steps_latex: list[tuple[str, str]]
    step_items: list[dict[str, str]]
    approach_table: list[ApproachRow]
    a_display: str = ""
    a_latex: str = ""
    params: PiecewiseParams | None = None
    is_right_linear: bool = False
    left_tree: ast.Expression | None = None
    right_tree: ast.Expression | None = None


@dataclass(frozen=True)
class PresetCase:
    """Test preset definition with free-form expressions and expected outputs."""

    id: str
    name: str
    short_label: str
    summary: str
    spec: PiecewiseSpec
    expected_continuous: bool
    expected_fa: float | None
    expected_left: float | None
    expected_right: float | None
    note: str
    params: PiecewiseParams | None = None


PRESETS: tuple[PresetCase, ...] = (
    PresetCase(
        id="preset_1",
        name="Preset 1: Kontinu",
        short_label="Preset 1: Kontinu",
        summary="x + 1 dan x² - 1 di a = 2",
        spec=PiecewiseSpec(left_expr="x + 1", right_expr="x^2 - 1", a_expr="2"),
        params=PiecewiseParams(p=1.0, q=1.0, r=1.0, s=0.0, t=-1.0, a=2.0),
        expected_continuous=True,
        expected_fa=3.0,
        expected_left=3.0,
        expected_right=3.0,
        note="f(2) = 3, limit kiri 3, limit kanan 3",
    ),
    PresetCase(
        id="preset_2",
        name="Preset 2: Kontinu (a < 0)",
        short_label="Preset 2: Kontinu (a < 0)",
        summary="x + 1 dan x² - 1 di a = -1",
        spec=PiecewiseSpec(left_expr="x + 1", right_expr="x^2 - 1", a_expr="-1"),
        params=PiecewiseParams(p=1.0, q=1.0, r=1.0, s=0.0, t=-1.0, a=-1.0),
        expected_continuous=True,
        expected_fa=0.0,
        expected_left=0.0,
        expected_right=0.0,
        note="f(-1) = 0 dari kedua cabang",
    ),
    PresetCase(
        id="preset_3",
        name="Preset 3: Tidak Kontinu",
        short_label="Preset 3: Tidak Kontinu",
        summary="x dan x² + 2 di a = 1",
        spec=PiecewiseSpec(left_expr="x", right_expr="x^2 + 2", a_expr="1"),
        params=PiecewiseParams(p=1.0, q=0.0, r=1.0, s=0.0, t=2.0, a=1.0),
        expected_continuous=False,
        expected_fa=3.0,
        expected_left=1.0,
        expected_right=3.0,
        note="Limit kiri 1, limit kanan 3, f(1) = 3",
    ),
    PresetCase(
        id="preset_4",
        name="Preset 4: Tidak Kontinu (Linear)",
        short_label="Preset 4: Tidak Kontinu (Linear)",
        summary="3x - 1 dan 2x + 1 di a = 0",
        spec=PiecewiseSpec(left_expr="3x - 1", right_expr="2x + 1", a_expr="0"),
        params=PiecewiseParams(p=3.0, q=-1.0, r=0.0, s=2.0, t=1.0, a=0.0),
        expected_continuous=False,
        expected_fa=1.0,
        expected_left=-1.0,
        expected_right=1.0,
        note="Kedua cabang linear, terdapat loncatan",
    ),
    PresetCase(
        id="preset_5",
        name="Preset 5: Kontinu (Linear)",
        short_label="Preset 5: Kontinu (Linear)",
        summary="2x + 1 dan x + 3 di a = 2",
        spec=PiecewiseSpec(left_expr="2x + 1", right_expr="x + 3", a_expr="2"),
        params=PiecewiseParams(p=2.0, q=1.0, r=0.0, s=1.0, t=3.0, a=2.0),
        expected_continuous=True,
        expected_fa=5.0,
        expected_left=5.0,
        expected_right=5.0,
        note="Kedua cabang linear, menyambung kontinu di x = 2",
    ),
    PresetCase(
        id="preset_6",
        name="Preset 6: Pangkat Kubik",
        short_label="Preset 6: Pangkat Kubik",
        summary="(x + 4)³ dan 8 di a = -2",
        spec=PiecewiseSpec(left_expr="(x + 4)^3", right_expr="8", a_expr="-2"),
        expected_continuous=True,
        expected_fa=8.0,
        expected_left=8.0,
        expected_right=8.0,
        note="Cabang kiri kubik (-2 + 4)³ = 8, menyambung kontinu",
    ),
)

PRESET_BY_ID: dict[str, PresetCase] = {preset.id: preset for preset in PRESETS}


def normalize_zero(value: float, tol: float = 1e-12) -> float:
    """Convert near-zero floats (including -0.0) to canonical 0.0."""
    val = float(value)
    if abs(val) < tol:
        return 0.0
    return val


def format_number(value: float, max_decimals: int = 6) -> str:
    """Format numbers cleanly without trailing zeroes or floating-point artifacts."""
    val = normalize_zero(value)
    nearest_int = round(val)
    if math.isclose(val, nearest_int, rel_tol=0.0, abs_tol=1e-9):
        return str(int(nearest_int))

    rounded = round(val, max_decimals)
    if abs(rounded) < 1e-12:
        return "0"

    formatted = f"{rounded:.{max_decimals}f}".rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _to_superscript(n: int) -> str:
    return str(n).translate(_ASCII_TO_SUP)


def _replace_unicode_nth_radicals(expr: str) -> str:
    """Convert superscript nth-root notation (e.g. ⁴√16, ³√(x+1)) into root(..., n)."""
    pattern = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)\s*√\s*")
    out: list[str] = []
    pos = 0
    while True:
        match = pattern.search(expr, pos)
        if not match:
            out.append(expr[pos:])
            break
        # If superscript immediately follows 'x' or ')' without space, treat as power on preceding token (rare, skip)
        out.append(expr[pos : match.start()])
        deg_str = match.group(1).translate(_SUP_TO_ASCII)
        after = match.end()
        if after < len(expr) and expr[after] == "(":
            depth = 0
            end_idx = after
            while end_idx < len(expr):
                ch = expr[end_idx]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
                end_idx += 1
            if depth == 0:
                inner = expr[after + 1 : end_idx]
                out.append(f"root({inner}, {deg_str})")
                pos = end_idx + 1
                continue
        tok_match = re.match(r"([xX]\b|\d+(?:\.\d+)?)", expr[after:])
        if tok_match:
            out.append(f"root({tok_match.group(1)}, {deg_str})")
            pos = after + tok_match.end()
            continue
        out.append(match.group(0))
        pos = after
    return "".join(out)


def _safe_sqrt(val: float) -> float:
    if val < -1e-12:
        raise ValueError(
            "Akar kuadrat dari bilangan negatif tidak terdefinisi di bilangan real."
        )
    return math.sqrt(max(0.0, val))


def _safe_cbrt(val: float) -> float:
    if abs(val) < 1e-12:
        return 0.0
    return math.copysign(abs(val) ** (1.0 / 3.0), val)


def _safe_nth_root(val: float, degree: float) -> float:
    if abs(degree) < 1e-12:
        raise ValueError("Pangkat akar tidak boleh nol.")
    if val < -1e-12:
        nearest = round(degree)
        if math.isclose(degree, nearest, rel_tol=0.0, abs_tol=1e-9) and int(nearest) % 2 != 0:
            return -((-val) ** (1.0 / float(nearest)))
        raise ValueError(
            "Akar berpangkat genap dari bilangan negatif tidak terdefinisi di bilangan real."
        )
    return max(0.0, val) ** (1.0 / degree)


def _safe_akar(*args: float) -> float:
    if len(args) == 1:
        return _safe_sqrt(args[0])
    if len(args) == 2:
        return _safe_nth_root(args[0], args[1])
    raise ValueError("Fungsi akar menerima 1 atau 2 argumen, misal akar(x) atau akar(16, 4).")


def _preprocess_expression(raw: str) -> str:
    expr = raw.strip()
    expr = (
        expr.replace("−", "-")
        .replace("–", "-")
        .replace("×", "*")
        .replace("·", "*")
        .replace("÷", "/")
        .replace("^", "**")
        .replace("π", "pi")
    )

    if not re.search(r"\b(?:akar|root)\s*\(", expr, flags=re.IGNORECASE):
        expr = re.sub(r"(?<=\d),(?=\d)", ".", expr)

    # Convert Unicode nth-root radicals (e.g. ⁴√16, ³√(x+1)) before power superscripts
    expr = _replace_unicode_nth_radicals(expr)

    # Convert remaining Unicode superscripts into powers (e.g. x² -> x**2, (x+4)³ -> (x+4)**3)
    expr = re.sub(
        r"([0-9xX\)])([⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: f"{m.group(1)}**{m.group(2).translate(_SUP_TO_ASCII)}",
        expr,
    )

    # Normalize standalone X -> x
    expr = re.sub(r"\bX\b", "x", expr)

    # Support |...| absolute value bars
    expr = re.sub(r"\|([^|]+)\|", r"abs(\1)", expr)

    # Convert Unicode radical symbols √ and ∛ into function calls
    expr = expr.replace("√(", "sqrt(").replace("∛(", "cbrt(")
    expr = re.sub(r"√\s*(x\b|\d+(?:\.\d+)?)", r"sqrt(\1)", expr)
    expr = re.sub(r"∛\s*(x\b|\d+(?:\.\d+)?)", r"cbrt(\1)", expr)

    # Insert implicit multiplication safely without touching function names
    func_or_const = (
        r"(?:x\b|\(|sqrt\b|cbrt\b|akar\b|root\b|abs\b|sin\b|cos\b|tan\b|exp\b|ln\b|log\b|pi\b|e\b)"
    )
    expr = re.sub(rf"(\d|\))\s*(?={func_or_const})", r"\1*", expr, flags=re.IGNORECASE)
    expr = re.sub(
        r"(\bx)\s*(?=(?:\(|sqrt\b|cbrt\b|akar\b|root\b|abs\b|sin\b|cos\b|tan\b|exp\b|ln\b|log\b|pi\b|e\b))",
        r"\1*",
        expr,
        flags=re.IGNORECASE,
    )
    expr = re.sub(r"(\)|\bx)\s*(?=\d)", r"\1*", expr)
    return expr


def _eval_ast_node(node: ast.AST, x_val: float | None = None) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, x_val)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return float(node.value)

    if isinstance(node, ast.Name):
        name = node.id.lower()
        if name == "x":
            if x_val is None:
                raise ValueError("Titik sambung a harus berupa nilai konstan (tanpa variabel x).")
            return float(x_val)
        if name == "pi":
            return math.pi
        if name == "e":
            return math.e
        raise ValueError(
            "Simbol tidak dikenali. Gunakan variabel x, angka, pecahan, akar, atau sin/cos/exp."
        )

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, x_val)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError("Operator unary tidak didukung.")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, x_val)
        right = _eval_ast_node(node.right, x_val)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if abs(right) < 1e-15:
                raise ValueError("Pembagian dengan nol tidak diperbolehkan.")
            return left / right
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError("Pangkat terlalu besar untuk dievaluasi.")
            if left < 0 and not math.isclose(right, round(right), rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    "Pangkat pecahan dari bilangan negatif tidak terdefinisi di bilangan real."
                )
            return float(left**right)
        raise ValueError("Operator matematika tidak didukung.")

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.keywords:
            raise ValueError("Argumen kata kunci tidak didukung.")
        func_name = node.func.id.lower()
        eval_args = [_eval_ast_node(arg, x_val) for arg in node.args]
        if func_name == "sqrt":
            if len(eval_args) != 1:
                raise ValueError("sqrt membutuhkan 1 argumen, misal sqrt(x + 2).")
            return _safe_sqrt(eval_args[0])
        if func_name == "cbrt":
            if len(eval_args) != 1:
                raise ValueError("cbrt membutuhkan 1 argumen, misal cbrt(x + 1).")
            return _safe_cbrt(eval_args[0])
        if func_name == "akar":
            return _safe_akar(*eval_args)
        if func_name == "root":
            if len(eval_args) != 2:
                raise ValueError("root membutuhkan 2 argumen, misal root(x, 4).")
            return _safe_nth_root(eval_args[0], eval_args[1])
        if func_name == "abs":
            if len(eval_args) != 1:
                raise ValueError("abs membutuhkan 1 argumen.")
            return abs(eval_args[0])
        if func_name == "sin":
            if len(eval_args) != 1:
                raise ValueError("sin membutuhkan 1 argumen.")
            return math.sin(eval_args[0])
        if func_name == "cos":
            if len(eval_args) != 1:
                raise ValueError("cos membutuhkan 1 argumen.")
            return math.cos(eval_args[0])
        if func_name == "tan":
            if len(eval_args) != 1:
                raise ValueError("tan membutuhkan 1 argumen.")
            if abs(math.cos(eval_args[0])) < 1e-12:
                raise ValueError("tan tidak terdefinisi pada kelipatan ganjil π/2.")
            return math.tan(eval_args[0])
        if func_name == "exp":
            if len(eval_args) != 1:
                raise ValueError("exp membutuhkan 1 argumen.")
            if eval_args[0] > 700:
                raise ValueError("Nilai eksponensial terlalu besar.")
            return math.exp(eval_args[0])
        if func_name in {"ln", "log"}:
            if len(eval_args) != 1:
                raise ValueError(f"{func_name} membutuhkan 1 argumen.")
            if eval_args[0] <= 0:
                raise ValueError("Logaritma hanya terdefinisi untuk bilangan positif.")
            return math.log(eval_args[0]) if func_name == "ln" else math.log10(eval_args[0])

        raise ValueError(
            "Fungsi tidak dikenali. Gunakan sqrt, cbrt, akar, root, abs, sin, cos, tan, exp, atau ln."
        )

    raise ValueError(
        "Format rumus tidak valid. Contoh: 3x^2 + 16, (x + 4)^3, √(x + 2)."
    )


def _validate_ast_structure(node: ast.AST, *, allow_x: bool) -> None:
    """Validate AST nodes, function names, and identifiers structurally (domain-independent)."""
    if isinstance(node, ast.Expression):
        _validate_ast_structure(node.body, allow_x=allow_x)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Hanya konstanta bilangan real yang diperbolehkan.")
        return
    if isinstance(node, ast.Name):
        name = node.id.lower()
        if name == "x":
            if not allow_x:
                raise ValueError("Titik sambung a harus berupa nilai konstan (tanpa variabel x).")
            return
        if name in {"pi", "e"}:
            return
        raise ValueError(
            f"Simbol '{node.id}' tidak dikenali. Gunakan variabel x, angka, atau fungsi akar."
        )
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError("Operator unary tidak didukung.")
        _validate_ast_structure(node.operand, allow_x=allow_x)
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            raise ValueError("Operator matematika tidak didukung.")
        _validate_ast_structure(node.left, allow_x=allow_x)
        _validate_ast_structure(node.right, allow_x=allow_x)
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.keywords:
            raise ValueError("Argumen kata kunci tidak didukung.")
        fn = node.func.id.lower()
        allowed_arities = {
            "sqrt": (1,),
            "cbrt": (1,),
            "akar": (1, 2),
            "root": (2,),
            "abs": (1,),
            "sin": (1,),
            "cos": (1,),
            "tan": (1,),
            "exp": (1,),
            "ln": (1,),
            "log": (1,),
        }
        if fn not in allowed_arities:
            raise ValueError(
                f"Fungsi '{node.func.id}' tidak dikenali. Gunakan sqrt, cbrt, akar, root, abs, sin, cos, tan, exp, atau ln."
            )
        if len(node.args) not in allowed_arities[fn]:
            raise ValueError(f"Jumlah argumen untuk {fn}(...) tidak sesuai.")
        for arg in node.args:
            _validate_ast_structure(arg, allow_x=allow_x)
        return
    raise ValueError("Format rumus tidak valid. Contoh: 3x^2 + 16, (x + 4)^3, √(x + 2).")


def _is_radical_or_var(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id.lower() in {"x", "pi"}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id.lower() in {
            "sqrt",
            "cbrt",
            "akar",
            "root",
            "sin",
            "cos",
            "tan",
            "exp",
            "ln",
            "log",
        }
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return True
        if isinstance(node.op, ast.Pow) and _is_radical_or_var(node.left):
            return True
    return False


def _is_simple_coeff(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_simple_coeff(node.operand)
    return False


def _is_coeff_prefix_for_var(node: ast.AST) -> bool:
    """True when node multiplied directly with x can be written cleanly without '·'."""
    if _is_simple_coeff(node):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id.lower() in {"sqrt", "cbrt", "akar", "root"}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _is_simple_coeff(node.left) and _is_coeff_prefix_for_var(node.right)
    return False


def _format_degree_val(node: ast.AST) -> tuple[int | None, str]:
    try:
        deg_val = _eval_ast_node(node, x_val=None)
        deg_int = round(deg_val)
        if math.isclose(deg_val, deg_int, rel_tol=0.0, abs_tol=1e-9) and deg_int >= 2:
            return int(deg_int), str(int(deg_int))
    except ValueError:
        pass
    return None, _ast_to_pretty_text(node)


def _ast_to_pretty_text(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return _ast_to_pretty_text(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return format_number(float(node.value))
    if isinstance(node, ast.Name):
        low = node.id.lower()
        if low == "pi":
            return "π"
        return low
    if isinstance(node, ast.UnaryOp):
        inner = _ast_to_pretty_text(node.operand)
        if isinstance(node.operand, ast.BinOp) and isinstance(node.operand.op, (ast.Add, ast.Sub)):
            inner = f"({inner})"
        return f"-{inner}" if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp):
        left_s = _ast_to_pretty_text(node.left)
        right_s = _ast_to_pretty_text(node.right)
        if isinstance(node.op, ast.Add):
            if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub):
                return f"{left_s} - {_ast_to_pretty_text(node.right.operand)}"
            return f"{left_s} + {right_s}"
        if isinstance(node.op, ast.Sub):
            if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                right_s = f"({right_s})"
            return f"{left_s} - {right_s}"
        if isinstance(node.op, ast.Mult):
            l_wrap = (
                f"({left_s})"
                if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, (ast.Add, ast.Sub))
                else left_s
            )
            r_wrap = (
                f"({right_s})"
                if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub))
                else right_s
            )
            if _is_simple_coeff(node.left) and _is_radical_or_var(node.right):
                if left_s == "1":
                    return r_wrap
                if left_s == "-1":
                    return f"-{r_wrap}"
                return f"{l_wrap}{r_wrap}"
            if _is_coeff_prefix_for_var(node.left) and (
                (isinstance(node.right, ast.Name) and node.right.id.lower() == "x")
                or (
                    isinstance(node.right, ast.BinOp)
                    and isinstance(node.right.op, ast.Pow)
                    and isinstance(node.right.left, ast.Name)
                    and node.right.left.id.lower() == "x"
                )
            ):
                return f"{l_wrap}{r_wrap}"
            if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, (ast.Add, ast.Sub)) and isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                return f"{l_wrap}{r_wrap}"
            if isinstance(node.left, ast.Name) and node.left.id.lower() == "x" and isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                return f"{l_wrap}{r_wrap}"
            return f"{l_wrap} · {r_wrap}"
        if isinstance(node.op, ast.Div):
            l_wrap = (
                f"({left_s})"
                if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, (ast.Add, ast.Sub))
                else left_s
            )
            r_wrap = (
                f"({right_s})"
                if isinstance(node.right, ast.BinOp)
                and isinstance(node.right.op, (ast.Add, ast.Sub, ast.Mult, ast.Div))
                else right_s
            )
            return f"{l_wrap}/{r_wrap}"
        if isinstance(node.op, ast.Pow):
            l_wrap = (
                f"({left_s})"
                if isinstance(node.left, (ast.BinOp, ast.UnaryOp))
                else left_s
            )
            r_wrap = f"({right_s})" if isinstance(node.right, ast.BinOp) else right_s
            if re.fullmatch(r"\d+", right_s):
                return f"{l_wrap}{_to_superscript(int(right_s))}"
            return f"{l_wrap}^{r_wrap}"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id.lower()
        if fn in {"sqrt", "cbrt", "akar", "root"}:
            arg0 = node.args[0]
            arg0_s = _ast_to_pretty_text(arg0)
            needs_parens = isinstance(arg0, (ast.BinOp, ast.UnaryOp))
            rad_body = f"({arg0_s})" if needs_parens else arg0_s
            if fn == "sqrt" or (fn == "akar" and len(node.args) == 1):
                return f"√{rad_body}"
            if fn == "cbrt":
                return f"∛{rad_body}"
            deg_int, _ = _format_degree_val(node.args[1])
            if deg_int == 2:
                return f"√{rad_body}"
            if deg_int == 3:
                return f"∛{rad_body}"
            if deg_int is not None:
                return f"{_to_superscript(deg_int)}√{rad_body}"
            return f"akar({arg0_s}, {_ast_to_pretty_text(node.args[1])})"
        if fn == "abs":
            return f"|{_ast_to_pretty_text(node.args[0])}|"
        return f"{fn}({_ast_to_pretty_text(node.args[0])})"
    return ""


def _ast_to_latex(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return _ast_to_latex(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return format_number(float(node.value))
    if isinstance(node, ast.Name):
        low = node.id.lower()
        if low == "pi":
            return r"\pi"
        return low
    if isinstance(node, ast.UnaryOp):
        inner = _ast_to_latex(node.operand)
        if isinstance(node.operand, ast.BinOp) and isinstance(node.operand.op, (ast.Add, ast.Sub)):
            inner = f"({inner})"
        return f"-{inner}" if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp):
        left_s = _ast_to_latex(node.left)
        right_s = _ast_to_latex(node.right)
        if isinstance(node.op, ast.Add):
            if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub):
                return f"{left_s} - {_ast_to_latex(node.right.operand)}"
            return f"{left_s} + {right_s}"
        if isinstance(node.op, ast.Sub):
            if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                right_s = f"({right_s})"
            return f"{left_s} - {right_s}"
        if isinstance(node.op, ast.Mult):
            l_wrap = (
                f"({left_s})"
                if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, (ast.Add, ast.Sub))
                else left_s
            )
            r_wrap = (
                f"({right_s})"
                if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub))
                else right_s
            )
            if _is_simple_coeff(node.left) and _is_radical_or_var(node.right):
                if left_s == "1":
                    return r_wrap
                if left_s == "-1":
                    return f"-{r_wrap}"
                return f"{l_wrap}{r_wrap}"
            if _is_coeff_prefix_for_var(node.left) and (
                (isinstance(node.right, ast.Name) and node.right.id.lower() == "x")
                or (
                    isinstance(node.right, ast.BinOp)
                    and isinstance(node.right.op, ast.Pow)
                    and isinstance(node.right.left, ast.Name)
                    and node.right.left.id.lower() == "x"
                )
            ):
                return f"{l_wrap}{r_wrap}"
            if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, (ast.Add, ast.Sub)) and isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                return f"{l_wrap}{r_wrap}"
            if isinstance(node.left, ast.Name) and node.left.id.lower() == "x" and isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                return f"{l_wrap}{r_wrap}"
            return f"{l_wrap} \\cdot {r_wrap}"
        if isinstance(node.op, ast.Div):
            return f"\\frac{{{left_s}}}{{{right_s}}}"
        if isinstance(node.op, ast.Pow):
            l_wrap = (
                f"({left_s})"
                if isinstance(node.left, (ast.BinOp, ast.UnaryOp))
                else left_s
            )
            return f"{l_wrap}^{{{right_s}}}"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id.lower()
        if fn in {"sqrt", "cbrt", "akar", "root"}:
            arg0_s = _ast_to_latex(node.args[0])
            if fn == "sqrt" or (fn == "akar" and len(node.args) == 1):
                return f"\\sqrt{{{arg0_s}}}"
            if fn == "cbrt":
                return f"\\sqrt[3]{{{arg0_s}}}"
            deg_int, _ = _format_degree_val(node.args[1])
            if deg_int == 2:
                return f"\\sqrt{{{arg0_s}}}"
            return f"\\sqrt[{_ast_to_latex(node.args[1])}]{{{arg0_s}}}"
        if fn == "abs":
            return f"\\left|{_ast_to_latex(node.args[0])}\\right|"
        if fn == "exp":
            return f"e^{{{_ast_to_latex(node.args[0])}}}"
        return f"\\{fn}\\left({_ast_to_latex(node.args[0])}\\right)"
    return ""


class _XSubstituter(ast.NodeTransformer):
    """Replace every variable x with an AST subtree representing a."""

    def __init__(self, replacement: ast.AST) -> None:
        self.replacement = replacement

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id.lower() == "x":
            return ast.copy_location(self.replacement, node)
        return node


def _substitute_ast_to_latex(func_tree: ast.Expression, a_ast: ast.Expression) -> str:
    """Substitute x -> a into func_tree and render as clean LaTeX."""
    sub_body = _XSubstituter(a_ast.body).visit(ast.fix_missing_locations(ast.parse(ast.unparse(func_tree), mode="eval")))
    # Use _ast_to_latex on substituted AST, ensuring coeff*a stays clear with '·' when a is numeric
    return _ast_to_latex_substituted(sub_body)


def _ast_to_latex_substituted(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return _ast_to_latex_substituted(node.body)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left_s = _ast_to_latex_substituted(node.left)
        right_s = _ast_to_latex_substituted(node.right)
        l_wrap = (
            f"({left_s})"
            if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, (ast.Add, ast.Sub))
            else left_s
        )
        r_wrap = (
            f"({right_s})"
            if (isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)))
            or isinstance(node.right, ast.UnaryOp)
            or (isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and node.right.value < 0)
            else right_s
        )
        if _is_simple_coeff(node.left) and _is_radical_or_var(node.right):
            if left_s == "1":
                return r_wrap
            if left_s == "-1":
                return f"-{r_wrap}"
            return f"{l_wrap}{r_wrap}"
        return f"{l_wrap} \\cdot {r_wrap}"
    if isinstance(node, ast.BinOp):
        left_s = _ast_to_latex_substituted(node.left)
        right_s = _ast_to_latex_substituted(node.right)
        if isinstance(node.op, ast.Add):
            return f"{left_s} + {right_s}"
        if isinstance(node.op, ast.Sub):
            if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                right_s = f"({right_s})"
            elif isinstance(node.right, ast.UnaryOp) or (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, (int, float))
                and node.right.value < 0
            ):
                right_s = f"({right_s})"
            return f"{left_s} - {right_s}"
        if isinstance(node.op, ast.Div):
            return f"\\frac{{{left_s}}}{{{right_s}}}"
        if isinstance(node.op, ast.Pow):
            l_wrap = (
                f"({left_s})"
                if isinstance(node.left, (ast.BinOp, ast.UnaryOp))
                or (isinstance(node.left, ast.Constant) and isinstance(node.left.value, (int, float)) and node.left.value < 0)
                else left_s
            )
            return f"{l_wrap}^{{{right_s}}}"
    if isinstance(node, ast.UnaryOp):
        inner = _ast_to_latex_substituted(node.operand)
        if isinstance(node.operand, ast.BinOp) and isinstance(node.operand.op, (ast.Add, ast.Sub)):
            inner = f"({inner})"
        return f"-{inner}" if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id.lower()
        args_s = [_ast_to_latex_substituted(arg) for arg in node.args]
        if fn in {"sqrt", "cbrt", "akar", "root"}:
            if fn == "sqrt" or (fn == "akar" and len(args_s) == 1):
                return f"\\sqrt{{{args_s[0]}}}"
            if fn == "cbrt":
                return f"\\sqrt[3]{{{args_s[0]}}}"
            deg_int, _ = _format_degree_val(node.args[1])
            if deg_int == 2:
                return f"\\sqrt{{{args_s[0]}}}"
            return f"\\sqrt[{args_s[1]}]{{{args_s[0]}}}"
        if fn == "abs":
            return f"\\left|{args_s[0]}\\right|"
        if fn == "exp":
            return f"e^{{{args_s[0]}}}"
        return f"\\{fn}\\left({args_s[0]}\\right)"
    return _ast_to_latex(node)


def _extract_abs_ast(node: ast.AST) -> tuple[bool, ast.AST]:
    """Extract leading negative sign from an AST node for clean '+'/'-' joining."""
    body = node.body if isinstance(node, ast.Expression) else node
    if isinstance(body, ast.UnaryOp) and isinstance(body.op, ast.USub):
        return True, body.operand
    if isinstance(body, ast.Constant) and isinstance(body.value, (int, float)) and body.value < 0:
        return True, ast.Constant(value=abs(body.value))
    if isinstance(body, ast.BinOp) and isinstance(body.op, ast.Mult):
        left_neg, left_abs = _extract_abs_ast(body.left)
        if left_neg:
            return True, ast.BinOp(left=left_abs, op=ast.Mult(), right=body.right)
    if isinstance(body, ast.BinOp) and isinstance(body.op, ast.Div):
        left_neg, left_abs = _extract_abs_ast(body.left)
        if left_neg:
            return True, ast.BinOp(left=left_abs, op=ast.Div(), right=body.right)
    return False, body


def build_root_expression_text(coeff: float, degree: int, radicand: float | str) -> str:
    """Build clean user-friendly root string from multiplier, degree n, and radicand expression."""
    deg = max(2, int(degree))
    c_val = normalize_zero(coeff)
    if abs(c_val) < 1e-12:
        return "0"

    if isinstance(radicand, (int, float)):
        r_val = normalize_zero(float(radicand))
        r_str = format_number(r_val)
        rad_part = f"({r_str})" if r_val < 0 else r_str
    else:
        raw_rad = radicand.strip()
        if not raw_rad:
            rad_part = "x"
        elif re.fullmatch(r"(?:[xX]|\d+(?:[.,]\d+)?)", raw_rad):
            rad_part = raw_rad.lower() if raw_rad.lower() == "x" else raw_rad.replace(",", ".")
        else:
            rad_part = f"({raw_rad})"

    if deg == 2:
        radical = f"√{rad_part}"
    elif deg == 3:
        radical = f"∛{rad_part}"
    else:
        radical = f"{_to_superscript(deg)}√{rad_part}"

    if math.isclose(c_val, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return radical
    if math.isclose(c_val, -1.0, rel_tol=0.0, abs_tol=1e-9):
        return f"-{radical}"
    return f"{format_number(c_val)}{radical}"


def parse_function_expression(raw: str) -> ParsedParam:
    """Safely parse a free-form function expression f(x) allowing variable x and roots."""
    text = raw.strip()
    if not text:
        return ParsedParam(
            raw=raw, value=None, error="Rumus fungsi wajib diisi.", is_expression=False, allow_x=True
        )

    is_plain = bool(_PLAIN_NUMBER_RE.match(text))
    processed = _preprocess_expression(text)

    try:
        tree = ast.parse(processed, mode="eval")
        _validate_ast_structure(tree, allow_x=True)
        # Validate constant sub-expressions that contain no x (e.g. sqrt(-4))
        has_x = any(
            isinstance(n, ast.Name) and n.id.lower() == "x" for n in ast.walk(tree)
        )
        const_val: float | None = None
        if not has_x:
            const_val = normalize_zero(_eval_ast_node(tree, x_val=None))
            if isinstance(const_val, complex) or not math.isfinite(const_val):
                raise ValueError("Nilai berada di luar batas bilangan real terhingga.")
    except SyntaxError:
        return ParsedParam(
            raw=raw,
            value=None,
            error="Format rumus tidak valid. Contoh: 3x^2 + 16, (x + 4)^3, √(x + 2).",
            is_expression=not is_plain,
            allow_x=True,
        )
    except ValueError as exc:
        return ParsedParam(
            raw=raw,
            value=None,
            error=str(exc),
            is_expression=not is_plain,
            allow_x=True,
        )
    except (OverflowError, ZeroDivisionError, TypeError):
        return ParsedParam(
            raw=raw,
            value=None,
            error="Rumus menghasilkan nilai di luar batas bilangan real.",
            is_expression=not is_plain,
            allow_x=True,
        )

    disp_text = _ast_to_pretty_text(tree)
    disp_latex = _ast_to_latex(tree)
    is_neg, abs_ast = _extract_abs_ast(tree)
    abs_text = _ast_to_pretty_text(abs_ast)
    abs_latex = _ast_to_latex(abs_ast)
    body = tree.body
    is_compound = isinstance(body, ast.BinOp) and isinstance(body.op, (ast.Add, ast.Sub))

    return ParsedParam(
        raw=raw,
        value=const_val,
        error=None,
        is_expression=not is_plain,
        display_text=disp_text,
        display_latex=disp_latex,
        abs_text=abs_text,
        abs_latex=abs_latex,
        is_compound=is_compound,
        is_leading_negative=is_neg,
        ast_tree=tree,
        allow_x=True,
    )


def parse_math_expression(raw: str) -> ParsedParam:
    """Safely parse constant numeric expressions including roots, fractions, and π (no variable x)."""
    text = raw.strip()
    if not text:
        return ParsedParam(raw=raw, value=None, error="Nilai wajib diisi.", is_expression=False)

    is_plain = bool(_PLAIN_NUMBER_RE.match(text))
    processed = _preprocess_expression(text)

    try:
        tree = ast.parse(processed, mode="eval")
        _validate_ast_structure(tree, allow_x=False)
        val = _eval_ast_node(tree, x_val=None)
    except SyntaxError:
        return ParsedParam(
            raw=raw,
            value=None,
            error="Format tidak valid. Contoh: -2, 1/2, √2, 2√5, cbrt(8).",
            is_expression=not is_plain,
        )
    except ValueError as exc:
        return ParsedParam(
            raw=raw,
            value=None,
            error=str(exc),
            is_expression=not is_plain,
        )
    except (OverflowError, ZeroDivisionError, TypeError):
        return ParsedParam(
            raw=raw,
            value=None,
            error="Nilai berada di luar batas bilangan real terhingga.",
            is_expression=not is_plain,
        )

    if isinstance(val, complex) or not math.isfinite(val):
        return ParsedParam(
            raw=raw,
            value=None,
            error="Nilai berada di luar batas bilangan real terhingga.",
            is_expression=not is_plain,
        )

    norm_val = normalize_zero(val)
    if is_plain:
        disp = format_number(norm_val)
        is_neg = norm_val < -1e-12
        abs_disp = format_number(abs(norm_val))
        return ParsedParam(
            raw=raw,
            value=norm_val,
            error=None,
            is_expression=False,
            display_text=disp,
            display_latex=disp,
            abs_text=abs_disp,
            abs_latex=abs_disp,
            is_compound=False,
            is_leading_negative=is_neg,
            ast_tree=tree,
            allow_x=False,
        )

    disp_text = _ast_to_pretty_text(tree)
    disp_latex = _ast_to_latex(tree)
    is_neg, abs_ast = _extract_abs_ast(tree)
    abs_text = _ast_to_pretty_text(abs_ast)
    abs_latex = _ast_to_latex(abs_ast)
    body = tree.body
    is_compound = isinstance(body, ast.BinOp) and isinstance(body.op, (ast.Add, ast.Sub))

    return ParsedParam(
        raw=raw,
        value=norm_val,
        error=None,
        is_expression=True,
        display_text=disp_text,
        display_latex=disp_latex,
        abs_text=abs_text,
        abs_latex=abs_latex,
        is_compound=is_compound,
        is_leading_negative=is_neg,
        ast_tree=tree,
        allow_x=False,
    )


def eval_function_safe(tree: ast.Expression, x_val: float) -> float | None:
    """Safely evaluate a parsed function AST at x; return None if undefined/non-finite."""
    try:
        val = _eval_ast_node(tree, x_val=float(x_val))
    except (ValueError, OverflowError, ZeroDivisionError, TypeError):
        return None
    if isinstance(val, complex) or not math.isfinite(val):
        return None
    return normalize_zero(val)


def compute_one_sided_limit(tree: ast.Expression, a: float, side: str) -> float | None:
    """Compute left ('left') or right ('right') one-sided limit at x = a."""
    sign = -1.0 if side == "left" else 1.0
    deltas = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
    samples: list[float] = []
    for d in deltas:
        val = eval_function_safe(tree, a + sign * d)
        if val is None:
            return None
        samples.append(val)

    direct = eval_function_safe(tree, a)
    if direct is not None:
        # Verify continuous approach on that side (guards against step functions like abs(x)/x)
        if math.isclose(samples[-1], direct, rel_tol=1e-3, abs_tol=1e-4):
            return direct

    # Removable discontinuity / hole at x = a: check numerical convergence
    v_prev, v_last = samples[-2], samples[-1]
    if abs(v_last) > 1e8:
        return None
    if math.isclose(v_last, v_prev, rel_tol=1e-4, abs_tol=1e-5):
        nearest_int = round(v_last)
        if math.isclose(v_last, nearest_int, rel_tol=0.0, abs_tol=1e-6):
            return float(nearest_int)
        return normalize_zero(round(v_last, 9))
    return None


def validate_raw_params(
    raw_map: dict[str, str],
) -> tuple[PiecewiseParams | None, dict[str, ParsedParam]]:
    """Legacy helper: parse and validate 6 constant parameter strings (p, q, r, s, t, a)."""
    keys = ("p", "q", "r", "s", "t", "a")
    parsed_map: dict[str, ParsedParam] = {
        key: parse_math_expression(str(raw_map.get(key, ""))) for key in keys
    }
    if any(item.error is not None or item.value is None for item in parsed_map.values()):
        return None, parsed_map

    params = PiecewiseParams(
        p=float(parsed_map["p"].value),
        q=float(parsed_map["q"].value),
        r=float(parsed_map["r"].value),
        s=float(parsed_map["s"].value),
        t=float(parsed_map["t"].value),
        a=float(parsed_map["a"].value),
    )
    return params, parsed_map


def format_polynomial(terms: list[tuple[float, str]]) -> str:
    """Format polynomial (coeff, var) pairs cleanly without 0x or '+ -'."""
    parts: list[str] = []
    for raw_coeff, var in terms:
        coeff = normalize_zero(raw_coeff)
        if abs(coeff) < 1e-12:
            continue
        is_negative = coeff < 0
        abs_coeff = abs(coeff)
        if var:
            if math.isclose(abs_coeff, 1.0, rel_tol=0.0, abs_tol=1e-9):
                term_body = var
            else:
                term_body = f"{format_number(abs_coeff)}{var}"
        else:
            term_body = format_number(abs_coeff)

        if not parts:
            parts.append(f"-{term_body}" if is_negative else term_body)
        else:
            sign = " - " if is_negative else " + "
            parts.append(f"{sign}{term_body}")
    return "".join(parts) if parts else "0"


def format_left_expression(p: float, q: float, *, latex: bool = True) -> str:
    """Format linear branch px + q."""
    del latex
    return format_polynomial([(p, "x"), (q, "")])


def format_right_expression(r: float, s: float, t: float, *, latex: bool = True) -> str:
    """Format quadratic/linear branch rx^2 + sx + t."""
    sq_var = "x^2" if latex else "x²"
    return format_polynomial([(r, sq_var), (s, "x"), (t, "")])


def format_pretty_html(expr_plain: str) -> str:
    """Convert plain algebraic expression into clean typographic inline math HTML."""
    escaped = html_lib.escape(expr_plain)
    escaped = escaped.replace(" - ", " &minus; ")
    if escaped.startswith("-"):
        escaped = "&minus;" + escaped[1:]
    escaped = escaped.replace("x²", "__SQ_X__")
    escaped = re.sub(r"\bx\b", "<i>x</i>", escaped)
    return escaped.replace("__SQ_X__", "<i>x</i><sup>2</sup>")


def eval_left(x: float, p: float, q: float) -> float:
    """Evaluate left branch px + q."""
    return normalize_zero(p * x + q)


def eval_right(x: float, r: float, s: float, t: float) -> float:
    """Evaluate right branch rx^2 + sx + t."""
    return normalize_zero(r * (x**2) + s * x + t)


def evaluate_piecewise(x: float, params: PiecewiseParams) -> float:
    """Evaluate the piecewise function using strict if-else branch selection."""
    if x < params.a:
        return eval_left(x, params.p, params.q)
    return eval_right(x, params.r, params.s, params.t)


def build_approach_table_from_trees(
    left_tree: ast.Expression,
    right_tree: ast.Expression,
    a: float,
    left_rule: str,
    right_rule: str,
    *,
    include_center: bool = True,
) -> list[ApproachRow]:
    """Build 6-row or 7-row approach table around x = a for free-form AST trees."""
    points: list[tuple[float, str, str, str]] = [
        (-0.1, "left", "Sisi kiri (x < a)", "a - 0.1"),
        (-0.01, "left", "Sisi kiri (x < a)", "a - 0.01"),
        (-0.001, "left", "Sisi kiri (x < a)", "a - 0.001"),
    ]
    if include_center:
        points.append((0.0, "center", "Titik sambung (x = a)", "a"))
    points.extend(
        [
            (0.001, "right", "Sisi kanan (x > a)", "a + 0.001"),
            (0.01, "right", "Sisi kanan (x > a)", "a + 0.01"),
            (0.1, "right", "Sisi kanan (x > a)", "a + 0.1"),
        ]
    )

    rows: list[ApproachRow] = []
    for delta, side_key, side_label, delta_label in points:
        x_val = normalize_zero(a) if delta == 0.0 else normalize_zero(a + delta)
        if side_key == "left":
            fx_val = eval_function_safe(left_tree, x_val)
            side_short = "Kiri"
            rule_label = left_rule
        elif side_key == "center":
            fx_val = eval_function_safe(right_tree, x_val)
            side_short = "Titik a"
            rule_label = right_rule
        else:
            fx_val = eval_function_safe(right_tree, x_val)
            side_short = "Kanan"
            rule_label = right_rule

        rows.append(
            ApproachRow(
                side=side_short,
                side_key=side_key,
                side_label=side_label,
                delta_label=delta_label,
                x=x_val,
                fx=fx_val,
                x_formatted=format_number(x_val, max_decimals=4),
                fx_formatted="Tak terdefinisi"
                if fx_val is None
                else format_number(fx_val, max_decimals=6),
                rule_label=rule_label,
            )
        )
    return rows


def build_approach_table(
    params: PiecewiseParams, *, include_center: bool = True
) -> list[ApproachRow]:
    """Legacy wrapper building approach table from PiecewiseParams."""
    left_plain = format_left_expression(params.p, params.q, latex=False)
    right_plain = format_right_expression(params.r, params.s, params.t, latex=False)
    left_tree = parse_function_expression(left_plain).ast_tree
    right_tree = parse_function_expression(right_plain).ast_tree
    assert left_tree is not None and right_tree is not None
    return build_approach_table_from_trees(
        left_tree,
        right_tree,
        params.a,
        left_plain,
        right_plain,
        include_center=include_center,
    )


def _ast_to_sympy(node: ast.AST, x_sym: Any) -> Any:
    """Convert a validated AST expression into a SymPy expression without using sympify on raw text."""
    assert sp is not None
    if isinstance(node, ast.Expression):
        return _ast_to_sympy(node.body, x_sym)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        val = float(node.value)
        if math.isclose(val, round(val), rel_tol=0.0, abs_tol=1e-12):
            return sp.Integer(int(round(val)))
        rat = sp.Rational(str(node.value))
        if rat.q <= 10**6:
            return rat
        return sp.nsimplify(val, rational=True, tolerance=1e-9)
    if isinstance(node, ast.Name):
        low = node.id.lower()
        if low == "x":
            return x_sym
        if low == "pi":
            return sp.pi
        if low == "e":
            return sp.E
        raise ValueError(f"Simbol tidak dikenali: {node.id}")
    if isinstance(node, ast.UnaryOp):
        inner = _ast_to_sympy(node.operand, x_sym)
        if isinstance(node.op, ast.USub):
            return -inner
        return inner
    if isinstance(node, ast.BinOp):
        left = _ast_to_sympy(node.left, x_sym)
        right = _ast_to_sympy(node.right, x_sym)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id.lower()
        args = [_ast_to_sympy(arg, x_sym) for arg in node.args]
        if fn == "sqrt" or (fn == "akar" and len(args) == 1):
            return sp.sqrt(args[0])
        if fn == "cbrt":
            return sp.root(args[0], 3)
        if fn in {"akar", "root"}:
            if args[1] == 2:
                return sp.sqrt(args[0])
            return sp.root(args[0], args[1])
        if fn == "abs":
            return sp.Abs(args[0])
        if fn == "sin":
            return sp.sin(args[0])
        if fn == "cos":
            return sp.cos(args[0])
        if fn == "tan":
            return sp.tan(args[0])
        if fn == "exp":
            return sp.exp(args[0])
        if fn == "ln":
            return sp.log(args[0])
        if fn == "log":
            return sp.log(args[0], 10)
    raise ValueError("Node AST tidak dapat dikonversi ke SymPy.")


def _sympy_to_latex(expr: Any) -> str:
    assert sp is not None
    return sp.latex(expr, ln_notation=True)


def _sympy_wrap_mul(expr: Any) -> str:
    assert sp is not None
    latex_s = _sympy_to_latex(expr)
    if isinstance(expr, sp.Add):
        return rf"\left({latex_s}\right)"
    return latex_s


def _format_product_latex(left: Any, right: Any) -> str:
    assert sp is not None
    if left == 1:
        return _sympy_to_latex(right)
    if right == 1:
        return _sympy_to_latex(left)
    if left == -1:
        return f"-{_sympy_wrap_mul(right)}"
    return f"{_sympy_wrap_mul(left)} {_sympy_wrap_mul(right)}"


def _format_fraction_latex(num: Any, den: Any) -> str:
    assert sp is not None
    if den == 1:
        return _sympy_to_latex(num)
    return rf"\frac{{{_sympy_to_latex(num)}}}{{{_sympy_to_latex(den)}}}"


def _sympy_eval_at(expr: Any, x_sym: Any, a_sym: Any, a_val: float) -> tuple[Any, float | None]:
    """Evaluate a SymPy expression at x = a safely; return (exact_expr, finite_real_float_or_None)."""
    assert sp is not None
    try:
        exact = expr.subs(x_sym, a_sym)
        if exact.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
            return exact, None
        cval = complex(exact.evalf())
        if abs(cval.imag) > 1e-7 or not math.isfinite(cval.real):
            return exact, None
        return exact, normalize_zero(float(cval.real))
    except (ZeroDivisionError, TypeError, ValueError, OverflowError):
        return None, None


def _substitute_sympy_to_latex(
    expr: Any, x_sym: Any, a_ast: ast.Expression, a_sym: Any
) -> str:
    """Substitute x -> a into a SymPy expression while keeping the arithmetic uncollapsed."""
    assert sp is not None
    if x_sym not in expr.free_symbols:
        return _sympy_to_latex(expr)
    expr_str = str(expr)
    expr_str = expr_str.replace("Abs(", "abs(")
    expr_str = re.sub(r"\blog\(", "ln(", expr_str)
    expr_str = re.sub(r"\bE\b", "e", expr_str)
    try:
        parsed_ast = ast.parse(expr_str, mode="eval")
        _validate_ast_structure(parsed_ast, allow_x=True)
        return _substitute_ast_to_latex(parsed_ast, a_ast)
    except Exception:
        return _sympy_to_latex(sp.simplify(expr.subs(x_sym, a_sym)))


def _format_exact_and_decimal_latex(exact_val: Any, num_val: float) -> str:
    """Format final limit value cleanly, showing exact fraction/radical alongside decimal when helpful."""
    assert sp is not None
    num_str = format_number(num_val)
    if math.isclose(num_val, round(num_val), rel_tol=0.0, abs_tol=1e-9):
        return num_str

    try:
        exact_clean = sp.simplify(exact_val)
    except Exception:
        exact_clean = exact_val

    if isinstance(exact_clean, sp.Float):
        return num_str

    exact_latex = _sympy_to_latex(exact_clean)
    if isinstance(exact_clean, sp.Rational):
        try:
            if sp.Rational(num_str) == exact_clean:
                return f"{exact_latex} = {num_str}"
        except Exception:
            pass
        return rf"{exact_latex} \approx {num_str}"

    if exact_latex == num_str:
        return num_str
    return rf"{exact_latex} \approx {num_str}"


def _count_sqrt_atoms(expr: Any) -> int:
    assert sp is not None
    return sum(
        1
        for atom in expr.atoms(sp.Pow)
        if atom.exp in (sp.Rational(1, 2), sp.Rational(-1, 2))
    )


def _extract_sqrt_binomial(
    expr: Any, x_sym: Any, a_sym: Any
) -> tuple[Any, Any, Any, Any, Any] | None:
    """Detect binomial containing square root(s) suitable for conjugate multiplication.

    Returns (rest_factor, A, B, conjugate, rationalized_expr) where expr = rest_factor * (A - B),
    conjugate = A + B, and rationalized_expr = rest_factor * expand(A**2 - B**2).
    """
    assert sp is not None
    rest_factor = sp.Integer(1)
    target = expr

    if isinstance(expr, sp.Mul):
        sqrt_adds = [
            arg
            for arg in expr.args
            if isinstance(arg, sp.Add) and _count_sqrt_atoms(arg) > 0
        ]
        if len(sqrt_adds) == 1:
            target = sqrt_adds[0]
            other_args = [arg for arg in expr.args if arg is not target]
            rest_factor = sp.Mul(*other_args) if other_args else sp.Integer(1)
        else:
            expanded = sp.expand(expr)
            if isinstance(expanded, sp.Add) and _count_sqrt_atoms(expanded) > 0:
                target = expanded
            else:
                return None

    if not isinstance(target, sp.Add):
        return None

    sqrt_terms = [t for t in target.args if _count_sqrt_atoms(t) > 0]
    non_sqrt_terms = [t for t in target.args if _count_sqrt_atoms(t) == 0]

    if len(sqrt_terms) == 1 and len(non_sqrt_terms) >= 1:
        p_term = sqrt_terms[0]
        q_term = sp.Add(*non_sqrt_terms)
    elif len(sqrt_terms) == 2 and len(non_sqrt_terms) == 0:
        p_term = sqrt_terms[0]
        q_term = sqrt_terms[1]
    else:
        return None

    _, p_val = _sympy_eval_at(p_term, x_sym, a_sym, 0.0)
    _, q_val = _sympy_eval_at(q_term, x_sym, a_sym, 0.0)
    if p_val is None or q_val is None or abs(p_val) < 1e-9:
        return None

    if p_val >= 0:
        a_part, b_part = p_term, -q_term
    else:
        a_part, b_part = q_term, -p_term

    conj = a_part + b_part
    _, conj_val = _sympy_eval_at(conj, x_sym, a_sym, 0.0)
    if conj_val is None or abs(conj_val) < 1e-9:
        return None

    rationalized_bin = sp.expand(a_part**2 - b_part**2)
    if _count_sqrt_atoms(rationalized_bin) >= _count_sqrt_atoms(target):
        return None

    rationalized_expr = sp.expand(rest_factor * rationalized_bin) if rest_factor != 1 else rationalized_bin
    return rest_factor, a_part, b_part, conj, rationalized_expr


def _factor_expr(expr: Any, x_sym: Any, a_sym: Any) -> Any:
    """Factor polynomial/rational expression cleanly, supporting irrational roots if a is algebraic."""
    assert sp is not None
    try:
        factored = sp.factor(expr)
        if (
            a_sym.is_algebraic
            and not a_sym.is_rational
            and expr.is_polynomial(x_sym)
            and math.isclose(
                abs(complex(expr.subs(x_sym, a_sym).evalf())), 0.0, abs_tol=1e-9
            )
        ):
            _, f_at_a = _sympy_eval_at(factored, x_sym, a_sym, 0.0)
            if factored == expr or (f_at_a is not None and abs(f_at_a) < 1e-9):
                ext_factored = sp.factor(expr, extension=[a_sym])
                if ext_factored != expr:
                    return ext_factored
        return factored
    except Exception:
        return expr


def _resolve_abs_for_side(
    expr: Any, x_sym: Any, a_val: float, side: str
) -> tuple[Any, bool]:
    """Replace Abs(u) with +u or -u on the left/right side of x = a when unambiguous."""
    assert sp is not None
    abs_atoms = list(expr.atoms(sp.Abs))
    if not abs_atoms:
        return expr, False

    sign = -1.0 if side == "left" else 1.0
    sample_x = a_val + sign * 1e-4
    resolved = expr
    changed = False
    for atom in abs_atoms:
        inner = atom.args[0]
        try:
            cval = complex(inner.subs(x_sym, sample_x).evalf())
            if abs(cval.imag) <= 1e-9 and abs(cval.real) > 1e-12:
                replacement = inner if cval.real > 0 else -inner
                resolved = resolved.subs(atom, replacement)
                changed = True
        except Exception:
            continue
    return resolved, changed


def _extract_num_den(
    func_tree: ast.Expression, a_ast: ast.Expression, x_sym: Any
) -> tuple[Any, Any, str, str, str, str]:
    """Extract numerator/denominator SymPy expressions plus original & substituted LaTeX."""
    assert sp is not None
    body = func_tree.body
    if isinstance(body, ast.BinOp) and isinstance(body.op, ast.Div):
        num_ast = ast.Expression(body=body.left)
        den_ast = ast.Expression(body=body.right)
        num_sym = _ast_to_sympy(body.left, x_sym)
        den_sym = _ast_to_sympy(body.right, x_sym)
        orig_num_latex = _ast_to_latex(body.left)
        orig_den_latex = _ast_to_latex(body.right)
        sub_num_latex = _substitute_ast_to_latex(num_ast, a_ast)
        sub_den_latex = _substitute_ast_to_latex(den_ast, a_ast)
        return num_sym, den_sym, orig_num_latex, orig_den_latex, sub_num_latex, sub_den_latex

    expr_sym = _ast_to_sympy(func_tree, x_sym)
    num_sym, den_sym = sp.fraction(sp.together(expr_sym))
    a_sym = _ast_to_sympy(a_ast, x_sym)
    return (
        num_sym,
        den_sym,
        _sympy_to_latex(num_sym),
        _sympy_to_latex(den_sym),
        _substitute_sympy_to_latex(num_sym, x_sym, a_ast, a_sym),
        _substitute_sympy_to_latex(den_sym, x_sym, a_ast, a_sym),
    )


def _build_fa_step_details(
    right_tree: ast.Expression,
    a_ast: ast.Expression,
    a_val: float,
    a_latex: str,
    f_a: float | None,
) -> dict[str, Any]:
    """Build step 1 LaTeX and method metadata for evaluating f(a) via the right branch."""
    fa_sub = _substitute_ast_to_latex(right_tree, a_ast)
    if f_a is not None:
        fa_str = format_number(f_a)
        return {
            "latex": f"f({a_latex}) = {fa_sub} = {fa_str}",
            "method_label": "Substitusi cabang kanan",
            "explanation": "",
        }

    if sp is not None and isinstance(right_tree.body, ast.BinOp) and isinstance(right_tree.body.op, ast.Div):
        try:
            x_sym = sp.Symbol("x", real=True)
            a_sym = _ast_to_sympy(a_ast, x_sym)
            num_sym, den_sym, _, _, sub_num, sub_den = _extract_num_den(
                right_tree, a_ast, x_sym
            )
            _, num_val = _sympy_eval_at(num_sym, x_sym, a_sym, a_val)
            _, den_val = _sympy_eval_at(den_sym, x_sym, a_sym, a_val)
            if num_val is not None and den_val is not None and abs(den_val) < 1e-9:
                num_str = "0" if abs(num_val) < 1e-9 else format_number(num_val)
                return {
                    "latex": (
                        rf"f({a_latex}) = \frac{{{sub_num}}}{{{sub_den}}} "
                        rf"= \frac{{{num_str}}}{{0}} \;\text{{(Tak terdefinisi)}}"
                    ),
                    "method_label": "Tak terdefinisi",
                    "explanation": "Pembagian dengan nol saat substitusi ke cabang kanan sehingga f(a) tidak terdefinisi.",
                }
        except Exception:
            pass

    return {
        "latex": rf"f({a_latex}) = {fa_sub} \;\text{{(Tak terdefinisi)}}",
        "method_label": "Tak terdefinisi",
        "explanation": "Nilai f(a) tidak terdefinisi pada domain bilangan real.",
    }


def _limit_target_latex(expr: Any) -> str:
    assert sp is not None
    num_s, den_s = sp.fraction(expr)
    if den_s != 1:
        return _sympy_to_latex(expr)
    latex_s = _sympy_to_latex(expr)
    if isinstance(expr, sp.Add):
        return rf"\left({latex_s}\right)"
    return latex_s


def _build_limit_step_details(
    func_tree: ast.Expression,
    func_latex: str,
    a_ast: ast.Expression,
    a_val: float,
    a_latex: str,
    side: str,
    limit_val: float | None,
) -> dict[str, Any]:
    """Build step-by-step LaTeX (substitusi, pemfaktoran, kali sekawan, c/0, or L'Hopital)."""
    arrow = "^-" if side == "left" else "^+"
    lim_prefix = rf"\lim_{{x \to {a_latex}{arrow}}}"
    func_wrapped = (
        func_latex
        if isinstance(func_tree.body, ast.BinOp) and isinstance(func_tree.body.op, ast.Div)
        else rf"\left({func_latex}\right)"
    )

    direct = eval_function_safe(func_tree, a_val)
    if (
        direct is not None
        and limit_val is not None
        and math.isclose(direct, limit_val, rel_tol=1e-6, abs_tol=1e-6)
    ):
        sub_latex = _substitute_ast_to_latex(func_tree, a_ast)
        return {
            "latex": f"{lim_prefix} {func_wrapped} = {sub_latex} = {format_number(limit_val)}",
            "method_label": "Substitusi langsung",
            "explanation": "",
            "refined_limit": normalize_zero(direct),
        }

    sign = -1.0 if side == "left" else 1.0
    side_sample = eval_function_safe(func_tree, a_val + sign * 1e-4)
    if side_sample is None and limit_val is None:
        return {
            "latex": rf"{lim_prefix} {func_wrapped} \;\text{{(Tidak ada)}}",
            "method_label": "Limit tidak ada",
            "explanation": "Fungsi tidak terdefinisi pada bilangan real di sisi pendekatan x = a.",
            "refined_limit": None,
        }

    if sp is not None:
        try:
            x_sym = sp.Symbol("x", real=True)
            a_sym = _ast_to_sympy(a_ast, x_sym)
            num_sym, den_sym, orig_num, orig_den, sub_num, sub_den = _extract_num_den(
                func_tree, a_ast, x_sym
            )

            if den_sym != 1:
                _, num_at_a = _sympy_eval_at(num_sym, x_sym, a_sym, a_val)
                _, den_at_a = _sympy_eval_at(den_sym, x_sym, a_sym, a_val)

                # Subkasus 1: Bentuk c / 0 (c != 0) -> asimtot tegak / limit tidak ada
                if (
                    num_at_a is not None
                    and den_at_a is not None
                    and abs(den_at_a) < 1e-9
                    and abs(num_at_a) >= 1e-9
                ):
                    lines = [
                        rf"{lim_prefix} \frac{{{orig_num}}}{{{orig_den}}} &\xrightarrow{{\text{{cek}}}} \frac{{{sub_num}}}{{{sub_den}}} = \frac{{{format_number(num_at_a)}}}{{0}}",
                        r"&\implies \text{Limit tidak ada (penyebut nol)}",
                    ]
                    return {
                        "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                        "method_label": "Asimtot tegak",
                        "explanation": "Substitusi menghasilkan bentuk c/0 dengan penyebut nol sehingga limit tidak ada.",
                        "refined_limit": None,
                    }

                # Subkasus 2: Bentuk Tak Tentu 0 / 0
                if (
                    num_at_a is not None
                    and den_at_a is not None
                    and abs(num_at_a) < 1e-9
                    and abs(den_at_a) < 1e-9
                ):
                    rad_num = _extract_sqrt_binomial(num_sym, x_sym, a_sym)
                    rad_den = _extract_sqrt_binomial(den_sym, x_sym, a_sym)

                    # METODE A: Kali Sekawan (plus pemfaktoran lanjutan jika ada)
                    if rad_num is not None or rad_den is not None:
                        lines = [
                            rf"{lim_prefix} \frac{{{orig_num}}}{{{orig_den}}} &\xrightarrow{{\text{{substitusi}}}} \frac{{{sub_num}}}{{{sub_den}}} = \frac{{0}}{{0}} \;\text{{(bentuk tak tentu)}}"
                        ]

                        conj_factors: list[str] = []
                        if rad_num is not None:
                            conj_n_latex = _sympy_to_latex(rad_num[3])
                            conj_factors.append(rf"\frac{{{conj_n_latex}}}{{{conj_n_latex}}}")
                        if rad_den is not None:
                            conj_d_latex = _sympy_to_latex(rad_den[3])
                            conj_factors.append(rf"\frac{{{conj_d_latex}}}{{{conj_d_latex}}}")

                        lines.append(
                            rf"&= {lim_prefix} \frac{{{orig_num}}}{{{orig_den}}} \cdot "
                            + r" \cdot ".join(conj_factors)
                        )

                        if rad_num is not None and rad_den is not None:
                            poly_num = rad_num[4]
                            poly_den = rad_den[4]
                            extra_num = rad_den[3]
                            extra_den = rad_num[3]
                        elif rad_num is not None:
                            poly_num = rad_num[4]
                            poly_den = den_sym
                            extra_num = sp.Integer(1)
                            extra_den = rad_num[3]
                        else:
                            assert rad_den is not None
                            poly_num = num_sym
                            poly_den = rad_den[4]
                            extra_num = rad_den[3]
                            extra_den = sp.Integer(1)

                        num_step3 = _format_product_latex(poly_num, extra_num)
                        den_step3 = _format_product_latex(poly_den, extra_den)
                        lines.append(rf"&= {lim_prefix} \frac{{{num_step3}}}{{{den_step3}}}")

                        f_num = _factor_expr(poly_num, x_sym, a_sym)
                        f_den = _factor_expr(poly_den, x_sym, a_sym)
                        used_factoring = False
                        if f_num != poly_num or f_den != poly_den:
                            used_factoring = True
                            num_step3b = _format_product_latex(f_num, extra_num)
                            den_step3b = _format_product_latex(f_den, extra_den)
                            lines.append(rf"&= {lim_prefix} \frac{{{num_step3b}}}{{{den_step3b}}}")

                        red_num, red_den = sp.fraction(sp.cancel(f_num / f_den))
                        simp_num = (
                            red_num
                            if extra_num == 1
                            else (extra_num if red_num == 1 else red_num * extra_num)
                        )
                        simp_den = (
                            red_den
                            if extra_den == 1
                            else (extra_den if red_den == 1 else red_den * extra_den)
                        )
                        simplified = simp_num / simp_den

                        simp_num_latex = _format_product_latex(red_num, extra_num)
                        simp_den_latex = _format_product_latex(red_den, extra_den)
                        if simp_den == 1:
                            simp_target_latex = _limit_target_latex(simp_num)
                        else:
                            simp_target_latex = rf"\frac{{{simp_num_latex}}}{{{simp_den_latex}}}"

                        exact_s_num, s_num_val = _sympy_eval_at(simp_num, x_sym, a_sym, a_val)
                        exact_s_den, s_den_val = _sympy_eval_at(simp_den, x_sym, a_sym, a_val)
                        if (
                            s_num_val is not None
                            and s_den_val is not None
                            and abs(s_den_val) < 1e-9
                            and abs(s_num_val) >= 1e-9
                        ):
                            lines.append(rf"&= {lim_prefix} {simp_target_latex}")
                            lines.append(
                                rf"&\xrightarrow{{\text{{substitusi}}}} \frac{{{format_number(s_num_val)}}}{{0}} \implies \text{{Limit tidak ada}}"
                            )
                            return {
                                "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                                "method_label": "Kali sekawan & Pemfaktoran" if used_factoring else "Kali sekawan",
                                "explanation": "Setelah dikalikan sekawan, penyebut masih bernilai nol sehingga limit tidak ada.",
                                "refined_limit": None,
                            }

                        exact_val, num_val = _sympy_eval_at(simplified, x_sym, a_sym, a_val)
                        if num_val is not None:
                            if x_sym in simplified.free_symbols:
                                lines.append(rf"&= {lim_prefix} {simp_target_latex}")
                                if simp_den == 1:
                                    sub_simp = _substitute_sympy_to_latex(simp_num, x_sym, a_ast, a_sym)
                                else:
                                    sub_simp = rf"\frac{{{_substitute_sympy_to_latex(simp_num, x_sym, a_ast, a_sym)}}}{{{_substitute_sympy_to_latex(simp_den, x_sym, a_ast, a_sym)}}}"
                                final_latex = _format_exact_and_decimal_latex(exact_val, num_val)
                                lines.append(f"&= {sub_simp} = {final_latex}")
                            else:
                                final_latex = _format_exact_and_decimal_latex(exact_val, num_val)
                                lines.append(rf"&= {lim_prefix} {simp_target_latex} = {final_latex}")

                            method = (
                                "Kali sekawan & Pemfaktoran"
                                if used_factoring
                                else "Kali sekawan"
                            )
                            expl = (
                                "Bentuk tak tentu 0/0 dirasionalkan dengan perkalian sekawan lalu difaktorkan dan dicoret faktor pembuat nolnya."
                                if used_factoring
                                else "Bentuk tak tentu 0/0 dirasionalkan dengan mengalikan bentuk sekawan agar faktor pembuat nol dapat dicoret."
                            )
                            return {
                                "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                                "method_label": method,
                                "explanation": expl,
                                "refined_limit": normalize_zero(num_val),
                            }

                    # METODE B: Pemfaktoran
                    f_num = _factor_expr(num_sym, x_sym, a_sym)
                    f_den = _factor_expr(den_sym, x_sym, a_sym)
                    try:
                        red_num, red_den = sp.fraction(sp.cancel(f_num / f_den))
                    except Exception:
                        red_num, red_den = sp.fraction(sp.simplify(f_num / f_den))

                    # Jika cancel belum mencoret faktor irasional ketika a irasional, pakai simplify
                    _, rem_den_val = _sympy_eval_at(red_den, x_sym, a_sym, a_val)
                    _, rem_num_val = _sympy_eval_at(red_num, x_sym, a_sym, a_val)
                    if (
                        rem_num_val is not None
                        and rem_den_val is not None
                        and abs(rem_num_val) < 1e-9
                        and abs(rem_den_val) < 1e-9
                    ):
                        red_num, red_den = sp.fraction(sp.simplify(f_num / f_den))
                        _, rem_den_val = _sympy_eval_at(red_den, x_sym, a_sym, a_val)
                        _, rem_num_val = _sympy_eval_at(red_num, x_sym, a_sym, a_val)

                    reduced_changed = (red_num != num_sym or red_den != den_sym) and not (
                        rem_num_val is not None
                        and rem_den_val is not None
                        and abs(rem_num_val) < 1e-9
                        and abs(rem_den_val) < 1e-9
                    )
                    if reduced_changed:
                        lines = [
                            rf"{lim_prefix} \frac{{{orig_num}}}{{{orig_den}}} &\xrightarrow{{\text{{substitusi}}}} \frac{{{sub_num}}}{{{sub_den}}} = \frac{{0}}{{0}} \;\text{{(bentuk tak tentu)}}",
                            rf"&= {lim_prefix} \frac{{{_sympy_to_latex(f_num)}}}{{{_sympy_to_latex(f_den)}}}",
                        ]
                        simplified = red_num / red_den
                        simp_target_latex = _limit_target_latex(simplified)

                        if (
                            rem_num_val is not None
                            and rem_den_val is not None
                            and abs(rem_den_val) < 1e-9
                            and abs(rem_num_val) >= 1e-9
                        ):
                            lines.append(rf"&= {lim_prefix} {simp_target_latex}")
                            lines.append(
                                rf"&\xrightarrow{{\text{{substitusi}}}} \frac{{{format_number(rem_num_val)}}}{{0}} \implies \text{{Limit tidak ada}}"
                            )
                            return {
                                "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                                "method_label": "Pemfaktoran",
                                "explanation": "Setelah difaktorkan dan disederhanakan, penyebut masih bernilai nol sehingga limit tidak ada.",
                                "refined_limit": None,
                            }

                        exact_val, num_val = _sympy_eval_at(simplified, x_sym, a_sym, a_val)
                        if num_val is not None:
                            if x_sym in simplified.free_symbols:
                                lines.append(rf"&= {lim_prefix} {simp_target_latex}")
                                sub_simp = _substitute_sympy_to_latex(simplified, x_sym, a_ast, a_sym)
                                final_latex = _format_exact_and_decimal_latex(exact_val, num_val)
                                lines.append(f"&= {sub_simp} = {final_latex}")
                            else:
                                final_latex = _format_exact_and_decimal_latex(exact_val, num_val)
                                lines.append(rf"&= {lim_prefix} {simp_target_latex} = {final_latex}")

                            return {
                                "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                                "method_label": "Pemfaktoran",
                                "explanation": "Bentuk tak tentu 0/0 diselesaikan dengan memfaktorkan pembilang/penyebut lalu mencoret faktor pembuat nol.",
                                "refined_limit": normalize_zero(num_val),
                            }

                    # METODE C1: Penyederhanaan nilai mutlak satu sisi (misal |x - a| / (x - a))
                    res_num, ch_n = _resolve_abs_for_side(num_sym, x_sym, a_val, side)
                    res_den, ch_d = _resolve_abs_for_side(den_sym, x_sym, a_val, side)
                    if ch_n or ch_d:
                        canceled = sp.cancel(res_num / res_den)
                        exact_val, num_val = _sympy_eval_at(canceled, x_sym, a_sym, a_val)
                        if num_val is not None:
                            lines = [
                                rf"{lim_prefix} \frac{{{orig_num}}}{{{orig_den}}} &\xrightarrow{{\text{{substitusi}}}} \frac{{{sub_num}}}{{{sub_den}}} = \frac{{0}}{{0}} \;\text{{(bentuk tak tentu)}}",
                                rf"&= {lim_prefix} \frac{{{_sympy_to_latex(res_num)}}}{{{_sympy_to_latex(res_den)}}}",
                            ]
                            simp_target_latex = _limit_target_latex(canceled)
                            final_latex = _format_exact_and_decimal_latex(exact_val, num_val)
                            if x_sym in canceled.free_symbols:
                                lines.append(rf"&= {lim_prefix} {simp_target_latex}")
                                sub_simp = _substitute_sympy_to_latex(canceled, x_sym, a_ast, a_sym)
                                lines.append(f"&= {sub_simp} = {final_latex}")
                            else:
                                lines.append(rf"&= {lim_prefix} {simp_target_latex} = {final_latex}")
                            side_note = "kiri" if side == "left" else "kanan"
                            return {
                                "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                                "method_label": "Definisi nilai mutlak",
                                "explanation": f"Nilai mutlak dibuka sesuai tanda pada sisi {side_note} lalu faktor yang sama dicoret.",
                                "refined_limit": normalize_zero(num_val),
                            }

                    # METODE C2: Aturan L'Hopital untuk bentuk 0/0 transenden (sin, exp, akar pangkat > 2)
                    try:
                        d_num = sp.diff(num_sym, x_sym)
                        d_den = sp.diff(den_sym, x_sym)
                        _, dd_val = _sympy_eval_at(d_den, x_sym, a_sym, a_val)
                        if dd_val is not None and abs(dd_val) >= 1e-9:
                            lhop_expr = d_num / d_den
                            exact_val, num_val = _sympy_eval_at(lhop_expr, x_sym, a_sym, a_val)
                            if num_val is not None:
                                final_latex = _format_exact_and_decimal_latex(exact_val, num_val)
                                sub_lhop = rf"\frac{{{_substitute_sympy_to_latex(d_num, x_sym, a_ast, a_sym)}}}{{{_substitute_sympy_to_latex(d_den, x_sym, a_ast, a_sym)}}}"
                                lines = [
                                    rf"{lim_prefix} \frac{{{orig_num}}}{{{orig_den}}} &\xrightarrow{{\text{{substitusi}}}} \frac{{{sub_num}}}{{{sub_den}}} = \frac{{0}}{{0}} \;\text{{(bentuk tak tentu)}}",
                                    rf"&\xrightarrow{{\text{{L'H\^opital}}}} {lim_prefix} \frac{{{_sympy_to_latex(d_num)}}}{{{_sympy_to_latex(d_den)}}}",
                                    f"&= {sub_lhop} = {final_latex}",
                                ]
                                return {
                                    "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                                    "method_label": "Aturan L'Hôpital",
                                    "explanation": "Bentuk tak tentu 0/0 non-polinomial diselesaikan dengan menurunkan pembilang dan penyebut.",
                                    "refined_limit": normalize_zero(num_val),
                                }
                    except Exception:
                        pass

                    # METODE C3: Fallback aman untuk bentuk 0/0
                    if limit_val is not None:
                        lines = [
                            rf"{lim_prefix} \frac{{{orig_num}}}{{{orig_den}}} &\xrightarrow{{\text{{substitusi}}}} \frac{{{sub_num}}}{{{sub_den}}} = \frac{{0}}{{0}} \;\text{{(bentuk tak tentu)}}",
                            rf"&\xrightarrow{{\text{{pendekatan satu sisi}}}} {format_number(limit_val)}",
                        ]
                        return {
                            "latex": "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}",
                            "method_label": "Pendekatan limit satu sisi",
                            "explanation": "Substitusi awal berbentuk 0/0; nilai limit diperoleh dari pendekatan satu sisi di sekitar x = a.",
                            "refined_limit": limit_val,
                        }
        except Exception:
            pass

    if limit_val is not None:
        return {
            "latex": f"{lim_prefix} {func_wrapped} = {format_number(limit_val)}",
            "method_label": "Pendekatan limit satu sisi",
            "explanation": "Evaluasi langsung di x = a tidak terdefinisi; nilai limit diperoleh dari pendekatan satu sisi.",
            "refined_limit": limit_val,
        }
    return {
        "latex": rf"{lim_prefix} {func_wrapped} \;\text{{(Tidak ada)}}",
        "method_label": "Limit tidak ada",
        "explanation": "Limit satu sisi di x = a tidak ada atau tidak terdefinisi pada domain real.",
        "refined_limit": None,
    }


def analyze_piecewise(
    left_raw: str, right_raw: str, a_raw: str
) -> tuple[ContinuityResult | None, dict[str, ParsedParam]]:
    """Parse and analyze arbitrary piecewise expressions f1(x) (x < a) and f2(x) (x >= a)."""
    left_parsed = parse_function_expression(left_raw)
    right_parsed = parse_function_expression(right_raw)
    a_parsed = parse_math_expression(a_raw)
    parsed_map = {"left": left_parsed, "right": right_parsed, "a": a_parsed}

    if (
        left_parsed.error is not None
        or right_parsed.error is not None
        or a_parsed.error is not None
        or left_parsed.ast_tree is None
        or right_parsed.ast_tree is None
        or a_parsed.ast_tree is None
        or a_parsed.value is None
    ):
        return None, parsed_map

    a_val = float(a_parsed.value)
    a_disp = a_parsed.display_text
    a_latex = a_parsed.display_latex

    f_a = eval_function_safe(right_parsed.ast_tree, a_val)
    left_limit_num = compute_one_sided_limit(left_parsed.ast_tree, a_val, "left")
    right_limit_num = compute_one_sided_limit(right_parsed.ast_tree, a_val, "right")

    left_latex = left_parsed.display_latex
    right_latex = right_parsed.display_latex
    left_plain = left_parsed.display_text
    right_plain = right_parsed.display_text

    fa_details = _build_fa_step_details(
        right_parsed.ast_tree,
        a_parsed.ast_tree,
        a_val,
        a_latex,
        f_a,
    )
    left_details = _build_limit_step_details(
        left_parsed.ast_tree,
        left_latex,
        a_parsed.ast_tree,
        a_val,
        a_latex,
        "left",
        left_limit_num,
    )
    right_details = _build_limit_step_details(
        right_parsed.ast_tree,
        right_latex,
        a_parsed.ast_tree,
        a_val,
        a_latex,
        "right",
        right_limit_num,
    )

    left_limit = (
        left_details["refined_limit"]
        if left_details["method_label"] != "Limit tidak ada"
        else None
    )
    right_limit = (
        right_details["refined_limit"]
        if right_details["method_label"] != "Limit tidak ada"
        else None
    )

    is_defined = f_a is not None
    limits_equal = (
        left_limit is not None
        and right_limit is not None
        and math.isclose(left_limit, right_limit, rel_tol=TOL_REL, abs_tol=TOL_ABS)
    )
    equals_value = (
        is_defined
        and limits_equal
        and f_a is not None
        and left_limit is not None
        and math.isclose(f_a, left_limit, rel_tol=TOL_REL, abs_tol=TOL_ABS)
    )
    is_continuous = is_defined and limits_equal and equals_value
    criteria = ContinuityCriteria(
        is_defined=is_defined,
        limits_equal=limits_equal,
        equals_value=equals_value,
    )

    if is_continuous:
        jump_size: float | None = 0.0
    elif left_limit is not None and right_limit is not None:
        jump_size = normalize_zero(abs(right_limit - left_limit))
    else:
        jump_size = None

    status_label = "Kontinu" if is_continuous else "Tidak Kontinu"
    fa_str = "Tak terdefinisi" if f_a is None else format_number(f_a)
    left_str = "Tidak ada" if left_limit is None else format_number(left_limit)
    right_str = "Tidak ada" if right_limit is None else format_number(right_limit)

    if is_continuous:
        reason = (
            f"Nilai f({a_disp}) = {fa_str} terdefinisi dan sama dengan limit kiri ({left_str}) "
            f"serta limit kanan ({right_str})."
        )
    elif not is_defined:
        reason = f"Nilai f({a_disp}) tidak terdefinisi pada cabang kanan (x ≥ {a_disp}), sehingga fungsi tidak kontinu."
    elif left_limit is None or right_limit is None:
        reason = (
            f"Salah satu limit satu sisi di x = {a_disp} tidak ada atau tidak terdefinisi "
            f"(kiri: {left_str}, kanan: {right_str})."
        )
    elif not limits_equal and jump_size is not None:
        reason = (
            f"Limit kiri ({left_str}) tidak sama dengan limit kanan ({right_str}) "
            f"dengan f({a_disp}) = {fa_str}, terdapat loncatan sebesar {format_number(jump_size)}."
        )
    else:
        reason = (
            f"Limit di x = {a_disp} bernilai {left_str}, tetapi tidak sama dengan f({a_disp}) = {fa_str}."
        )

    piecewise_latex = (
        f"f(x) = \\begin{{cases}} {left_latex} & \\text{{jika }} x < {a_latex} \\\\ "
        f"{right_latex} & \\text{{jika }} x \\ge {a_latex} \\end{{cases}}"
    )
    compact_formula_latex = (
        f"f(x) = {left_latex}\\;\\;(x < {a_latex})"
        f"\\;\\;\\big|\\;\\;{right_latex}\\;\\;(x \\ge {a_latex})"
    )

    step_fa = fa_details["latex"]
    step_left = left_details["latex"]
    step_right = right_details["latex"]

    if is_continuous:
        step_check = (
            f"f({a_latex}) = \\lim_{{x \\to {a_latex}^-}} f(x) = "
            f"\\lim_{{x \\to {a_latex}^+}} f(x) = {fa_str} \\implies \\text{{Kontinu}}"
        )
    else:
        step_check = f"\\text{{Syarat kekontinuan di }} x = {a_latex} \\text{{ tidak terpenuhi}} \\implies \\text{{Tidak Kontinu}}"

    steps_latex = [
        ("1. Definisi Cabang", piecewise_latex),
        (f"2. Nilai Fungsi di x = {a_disp} (aturan x ≥ {a_disp})", step_fa),
        (f"3. Limit Kiri (x → {a_disp}⁻)", step_left),
        (f"4. Limit Kanan (x → {a_disp}⁺)", step_right),
        ("5. Uji Syarat Kekontinuan", step_check),
    ]
    step_items = [
        {
            "title": f"1. Nilai Fungsi f({a_disp})",
            "rule_note": f"Cabang kanan (x ≥ {a_disp})",
            "method_label": fa_details["method_label"],
            "explanation": fa_details["explanation"],
            "latex": step_fa,
            "result_formatted": fa_str,
            "branch": "right",
        },
        {
            "title": f"2. Limit Kiri (x → {a_disp}⁻)",
            "rule_note": f"Cabang kiri (x < {a_disp})",
            "method_label": left_details["method_label"],
            "explanation": left_details["explanation"],
            "latex": step_left,
            "result_formatted": left_str,
            "branch": "left",
        },
        {
            "title": f"3. Limit Kanan (x → {a_disp}⁺)",
            "rule_note": f"Cabang kanan (x ≥ {a_disp})",
            "method_label": right_details["method_label"],
            "explanation": right_details["explanation"],
            "latex": step_right,
            "result_formatted": right_str,
            "branch": "right",
        },
    ]

    approach_table = build_approach_table_from_trees(
        left_parsed.ast_tree,
        right_parsed.ast_tree,
        a_val,
        left_plain,
        right_plain,
        include_center=True,
    )

    return (
        ContinuityResult(
            a_value=a_val,
            f_a=f_a,
            left_limit=left_limit,
            right_limit=right_limit,
            is_continuous=is_continuous,
            criteria=criteria,
            jump_size=jump_size,
            status_label=status_label,
            reason=reason,
            left_latex=left_latex,
            right_latex=right_latex,
            left_plain=left_plain,
            right_plain=right_plain,
            piecewise_latex=piecewise_latex,
            compact_formula_latex=compact_formula_latex,
            steps_latex=steps_latex,
            step_items=step_items,
            approach_table=approach_table,
            a_display=a_disp,
            a_latex=a_latex,
            left_tree=left_parsed.ast_tree,
            right_tree=right_parsed.ast_tree,
        ),
        parsed_map,
    )


def analyze_continuity(params: PiecewiseParams) -> ContinuityResult:
    """Legacy wrapper analyzing PiecewiseParams via the free-form engine."""
    left_plain = format_left_expression(params.p, params.q, latex=False)
    right_plain = format_right_expression(params.r, params.s, params.t, latex=False)
    a_str = format_number(params.a)
    res, _ = analyze_piecewise(left_plain, right_plain, a_str)
    assert res is not None
    return ContinuityResult(
        a_value=res.a_value,
        f_a=res.f_a,
        left_limit=res.left_limit,
        right_limit=res.right_limit,
        is_continuous=res.is_continuous,
        criteria=res.criteria,
        jump_size=res.jump_size,
        status_label=res.status_label,
        reason=res.reason,
        left_latex=res.left_latex,
        right_latex=res.right_latex,
        left_plain=res.left_plain,
        right_plain=res.right_plain,
        piecewise_latex=res.piecewise_latex,
        compact_formula_latex=res.compact_formula_latex,
        steps_latex=res.steps_latex,
        step_items=res.step_items,
        approach_table=res.approach_table,
        a_display=res.a_display,
        a_latex=res.a_latex,
        params=params,
        is_right_linear=abs(params.r) < 1e-12,
        left_tree=res.left_tree,
        right_tree=res.right_tree,
    )


def generate_plot_data_from_trees(
    left_tree: ast.Expression,
    right_tree: ast.Expression,
    a: float,
    half_span: float = 5.0,
    num_points: int = 300,
) -> dict[str, object]:
    """Sample left and right AST expressions safely with None breaks at singularities/domain edges."""
    x_min = a - half_span
    x_max = a + half_span

    x_left_arr = np.linspace(x_min, a - 1e-4, num_points)
    x_right_arr = np.linspace(a, x_max, num_points)

    y_left: list[float | None] = []
    for xv in x_left_arr:
        val = eval_function_safe(left_tree, float(xv))
        y_left.append(val if val is not None and abs(val) < 1e4 else None)

    y_right: list[float | None] = []
    for xv in x_right_arr:
        val = eval_function_safe(right_tree, float(xv))
        y_right.append(val if val is not None and abs(val) < 1e4 else None)

    finite_vals = [v for v in y_left + y_right if v is not None]
    if not finite_vals:
        y_range = [-5.0, 5.0]
    else:
        arr = np.array(finite_vals, dtype=float)
        # Use robust percentile bounds when vertical asymptotes create extreme outliers
        y_low = float(np.percentile(arr, 2)) if len(arr) > 20 else float(np.min(arr))
        y_high = float(np.percentile(arr, 98)) if len(arr) > 20 else float(np.max(arr))
        if abs(np.max(arr) - np.min(arr)) <= 50.0:
            y_low = float(np.min(arr))
            y_high = float(np.max(arr))
        span = y_high - y_low
        pad = 2.0 if span < 1e-6 else max(0.75, span * 0.14)
        y_range = [y_low - pad, y_high + pad]

    return {
        "x_left": x_left_arr.tolist(),
        "y_left": y_left,
        "x_right": x_right_arr.tolist(),
        "y_right": y_right,
        "x_range": [x_min, x_max],
        "y_range": y_range,
    }


def generate_plot_data(
    params: PiecewiseParams,
    half_span: float = 5.0,
    num_points: int = 240,
) -> dict[str, object]:
    """Legacy wrapper generating plot coordinates from PiecewiseParams."""
    x_min = params.a - half_span
    x_max = params.a + half_span
    x_left = np.linspace(x_min, params.a - 1e-4, num_points)
    y_left = params.p * x_left + params.q
    x_right = np.linspace(params.a, x_max, num_points)
    y_right = params.r * (x_right**2) + params.s * x_right + params.t
    all_y = np.concatenate([y_left, y_right])
    y_min = float(np.min(all_y))
    y_max = float(np.max(all_y))
    span = y_max - y_min
    pad = 2.0 if span < 1e-6 else max(0.75, span * 0.14)
    return {
        "x_left": x_left,
        "y_left": y_left,
        "x_right": x_right,
        "y_right": y_right,
        "x_range": [x_min, x_max],
        "y_range": [y_min - pad, y_max + pad],
    }


def verify_preset(preset: PresetCase) -> dict[str, object]:
    """Run continuity analysis on a preset and check against expected ground truth."""
    result, _ = analyze_piecewise(
        preset.spec.left_expr, preset.spec.right_expr, preset.spec.a_expr
    )
    if result is None:
        return {"preset": preset, "result": None, "passed": False}

    fa_ok = (
        (result.f_a is None and preset.expected_fa is None)
        or (
            result.f_a is not None
            and preset.expected_fa is not None
            and math.isclose(result.f_a, preset.expected_fa, rel_tol=TOL_REL, abs_tol=TOL_ABS)
        )
    )
    left_ok = (
        (result.left_limit is None and preset.expected_left is None)
        or (
            result.left_limit is not None
            and preset.expected_left is not None
            and math.isclose(result.left_limit, preset.expected_left, rel_tol=TOL_REL, abs_tol=TOL_ABS)
        )
    )
    right_ok = (
        (result.right_limit is None and preset.expected_right is None)
        or (
            result.right_limit is not None
            and preset.expected_right is not None
            and math.isclose(result.right_limit, preset.expected_right, rel_tol=TOL_REL, abs_tol=TOL_ABS)
        )
    )
    passed = result.is_continuous == preset.expected_continuous and fa_ok and left_ok and right_ok
    return {"preset": preset, "result": result, "passed": passed}


def export_report_csv(result: ContinuityResult) -> str:
    """Serialize analysis summary and approach table as UTF-8 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    a_str = result.a_display or format_number(result.a_value)
    writer.writerow(["Bagian", "Parameter / Metrik", "Nilai"])
    writer.writerow(["Fungsi Kiri (x < a)", result.left_plain, f"x < {a_str}"])
    writer.writerow(["Fungsi Kanan (x >= a)", result.right_plain, f"x >= {a_str}"])
    writer.writerow(["Titik Sambung (a)", "x = a", a_str])
    writer.writerow(
        ["Evaluasi", f"f({a_str})", "Tak terdefinisi" if result.f_a is None else format_number(result.f_a)]
    )
    writer.writerow(
        [
            "Evaluasi",
            f"Limit Kiri (x -> {a_str}-)",
            "Tidak ada" if result.left_limit is None else format_number(result.left_limit),
        ]
    )
    writer.writerow(
        [
            "Evaluasi",
            f"Limit Kanan (x -> {a_str}+)",
            "Tidak ada" if result.right_limit is None else format_number(result.right_limit),
        ]
    )
    writer.writerow(["Evaluasi", "Status Kekontinuan", result.status_label])
    writer.writerow(
        [
            "Evaluasi",
            "Besar Loncatan",
            "-" if result.jump_size is None else format_number(result.jump_size),
        ]
    )
    writer.writerow(["Evaluasi", "Alasan", result.reason])
    writer.writerow([])
    writer.writerow(["Posisi", "Titik", "Nilai x", "Aturan", "Nilai f(x)"])
    for row in result.approach_table:
        writer.writerow(
            [row.side_label, row.delta_label, row.x_formatted, row.rule_label, row.fx_formatted]
        )
    return buf.getvalue()


def export_report_txt(result: ContinuityResult) -> str:
    """Serialize analysis summary and approach table as clean plain-text report."""
    a_str = result.a_display or format_number(result.a_value)
    fa_str = "Tak terdefinisi" if result.f_a is None else format_number(result.f_a)
    left_str = "Tidak ada" if result.left_limit is None else format_number(result.left_limit)
    right_str = "Tidak ada" if result.right_limit is None else format_number(result.right_limit)
    jump_str = "-" if result.jump_size is None else format_number(result.jump_size)
    lines = [
        "Laporan Kekontinuan Fungsi Potongan",
        "=" * 56,
        f"Cabang Kiri  (x < {a_str})  : f1(x) = {result.left_plain}",
        f"Cabang Kanan (x >= {a_str}) : f2(x) = {result.right_plain}",
        "",
        f"Nilai f({a_str})  : {fa_str}",
        f"Limit Kiri   : {left_str}",
        f"Limit Kanan  : {right_str}",
        f"Status       : {result.status_label}",
        f"Loncatan     : {jump_str}",
        f"Alasan       : {result.reason}",
        "",
        "Tabel Pendekatan Sekitar a:",
        f"{'Posisi':<22} {'Titik':<11} {'x':>10} {'Aturan':<18} {'f(x)':>15}",
        "-" * 78,
    ]
    for row in result.approach_table:
        lines.append(
            f"{row.side_label:<22} {row.delta_label:<11} {row.x_formatted:>10} {row.rule_label:<18} {row.fx_formatted:>15}"
        )
    return "\n".join(lines)
