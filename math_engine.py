"""Mathematical engine for Quiz 3 Matdas — Kasus C: Kekontinuan Fungsi Potongan."""

from __future__ import annotations

import ast
import csv
import html as html_lib
import io
import math
import re
from dataclasses import dataclass

import numpy as np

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
    left_limit = compute_one_sided_limit(left_parsed.ast_tree, a_val, "left")
    right_limit = compute_one_sided_limit(right_parsed.ast_tree, a_val, "right")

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

    left_latex = left_parsed.display_latex
    right_latex = right_parsed.display_latex
    left_plain = left_parsed.display_text
    right_plain = right_parsed.display_text

    piecewise_latex = (
        f"f(x) = \\begin{{cases}} {left_latex} & \\text{{jika }} x < {a_latex} \\\\ "
        f"{right_latex} & \\text{{jika }} x \\ge {a_latex} \\end{{cases}}"
    )
    compact_formula_latex = (
        f"f(x) = {left_latex}\\;\\;(x < {a_latex})"
        f"\\;\\;\\big|\\;\\;{right_latex}\\;\\;(x \\ge {a_latex})"
    )

    fa_sub = _substitute_ast_to_latex(right_parsed.ast_tree, a_parsed.ast_tree)
    left_sub = _substitute_ast_to_latex(left_parsed.ast_tree, a_parsed.ast_tree)
    right_sub = fa_sub

    step_fa = f"f({a_latex}) = {fa_sub} = {fa_str}" if f_a is not None else f"f({a_latex}) = {fa_sub} \\;\\text{{(Tak terdefinisi)}}"
    step_left = (
        f"\\lim_{{x \\to {a_latex}^-}} ({left_latex}) = {left_sub} = {left_str}"
        if left_limit is not None
        else f"\\lim_{{x \\to {a_latex}^-}} ({left_latex}) \\;\\text{{(Tidak ada)}}"
    )
    step_right = (
        f"\\lim_{{x \\to {a_latex}^+}} ({right_latex}) = {right_sub} = {right_str}"
        if right_limit is not None
        else f"\\lim_{{x \\to {a_latex}^+}} ({right_latex}) \\;\\text{{(Tidak ada)}}"
    )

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
            "latex": step_fa,
            "result_formatted": fa_str,
            "branch": "right",
        },
        {
            "title": f"2. Limit Kiri (x → {a_disp}⁻)",
            "rule_note": f"Cabang kiri (x < {a_disp})",
            "latex": step_left,
            "result_formatted": left_str,
            "branch": "left",
        },
        {
            "title": f"3. Limit Kanan (x → {a_disp}⁺)",
            "rule_note": f"Cabang kanan (x ≥ {a_disp})",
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
