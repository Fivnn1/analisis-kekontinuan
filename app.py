"""Dashboard Analisis Kekontinuan Fungsi Potongan (Quiz 3 Matdas — Kasus C)."""

from __future__ import annotations

import html
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from math_engine import (
    PRESET_BY_ID,
    PRESETS,
    ContinuityResult,
    ParsedParam,
    analyze_piecewise,
    build_root_expression_text,
    format_number,
    format_pretty_html,
    generate_plot_data_from_trees,
    parse_function_expression,
    parse_math_expression,
    verify_preset,
)

st.set_page_config(
    page_title="Fungsi Potongan — Analisis Kekontinuan",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_ITEMS: tuple[dict[str, str], ...] = (
    {
        "id": "ringkasan",
        "label": "Ringkasan",
        "icon": ":material/dashboard:",
        "title": "Analisis Kekontinuan Fungsi Potongan",
        "subtitle": "Ketik rumus bebas cabang kiri dan kanan, lihat grafik dua cabang, langkah substitusi, dan tabel pendekatan.",
    },
    {
        "id": "langkah",
        "label": "Langkah Hitung",
        "icon": ":material/functions:",
        "title": "Langkah Perhitungan Limit & Nilai Fungsi",
        "subtitle": "Substitusi runtut f(a), limit kiri, limit kanan, serta pemeriksaan tiga syarat kekontinuan.",
    },
    {
        "id": "grafik",
        "label": "Grafik Interaktif",
        "icon": ":material/show_chart:",
        "title": "Visualisasi Kurva Dua Cabang",
        "subtitle": "Grafik Plotly interaktif dengan titik batas berlubang, titik penuh f(a), dan kontrol zoom.",
    },
    {
        "id": "tabel",
        "label": "Tabel Pendekatan",
        "icon": ":material/table_chart:",
        "title": "Tabel Pendekatan Numerik di Sekitar a",
        "subtitle": "Evaluasi tujuh titik di sisi kiri, titik sambung x = a, dan sisi kanan fungsi potongan.",
    },
    {
        "id": "preset",
        "label": "Preset Kasus Uji",
        "icon": ":material/menu_book:",
        "title": "Daftar Preset Kasus Uji",
        "subtitle": "Enam kasus uji termasuk pangkat kubik dan bentuk linear untuk pemuatan satu klik.",
    },
)
NAV_BY_ID: dict[str, dict[str, str]] = {item["id"]: item for item in NAV_ITEMS}

FIELD_LABELS: dict[str, str] = {
    "left": "Cabang Kiri (x < a)",
    "right": "Cabang Kanan (x ≥ a)",
    "a": "Titik sambung a",
}

TARGET_TO_KEY: dict[str, str] = {
    "Cabang Kiri": "expr_left",
    "Cabang Kanan": "expr_right",
    "Titik a": "expr_a",
}


def _inject_styles() -> None:
    css_path = Path(__file__).parent / "styles.css"
    css_text = css_path.read_text(encoding="utf-8")
    st.html(f"<style>{css_text}</style>")


def _init_session_state() -> None:
    default_preset = PRESETS[0]
    spec = default_preset.spec
    defaults: dict[str, object] = {
        "active_section": "ringkasan",
        "sidebar_collapsed": False,
        "active_preset_id": default_preset.id,
        "graph_revision": 0,
        "expr_left": spec.left_expr,
        "expr_right": spec.right_expr,
        "expr_a": spec.a_expr,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def load_preset(preset_id: str, section: str | None = None) -> None:
    """Load preset function expressions into session_state in one click."""
    preset = PRESET_BY_ID[preset_id]
    spec = preset.spec
    st.session_state["active_preset_id"] = preset.id
    st.session_state["expr_left"] = spec.left_expr
    st.session_state["expr_right"] = spec.right_expr
    st.session_state["expr_a"] = spec.a_expr
    if section is not None:
        st.session_state["active_section"] = section


def _load_root_example() -> None:
    """Load a clean continuous radical function example: √(x + 2) and x at a = 2."""
    st.session_state["active_preset_id"] = None
    st.session_state["expr_left"] = "√(x + 2)"
    st.session_state["expr_right"] = "x"
    st.session_state["expr_a"] = "2"


def _apply_root_builder(expr_text: str, *, mode: str) -> None:
    """Insert or append built root expression into the chosen target expression."""
    target_label = st.session_state.get("rb_target") or "Cabang Kiri"
    state_key = TARGET_TO_KEY.get(target_label, "expr_left")
    current = str(st.session_state.get(state_key, "")).strip()

    if mode == "append" and current and current != "0":
        st.session_state[state_key] = f"{current} + {expr_text}"
    else:
        st.session_state[state_key] = expr_text
    st.session_state["active_preset_id"] = None


def _next_preset() -> None:
    current_id = st.session_state.get("active_preset_id")
    ids = [preset.id for preset in PRESETS]
    idx = ids.index(current_id) if current_id in ids else -1
    next_id = ids[(idx + 1) % len(ids)]
    load_preset(next_id)


def _reset_default() -> None:
    load_preset(PRESETS[0].id)


def _on_manual_expr_change() -> None:
    st.session_state["active_preset_id"] = None


def _set_section(section_id: str) -> None:
    st.session_state["active_section"] = section_id


def _toggle_sidebar() -> None:
    st.session_state["sidebar_collapsed"] = not bool(st.session_state["sidebar_collapsed"])


def _reset_graph() -> None:
    st.session_state["graph_revision"] = int(st.session_state["graph_revision"]) + 1


def _render_sidebar_rail(result: ContinuityResult | None) -> None:
    collapsed = bool(st.session_state["sidebar_collapsed"])
    active_section = st.session_state["active_section"]

    with st.container(key="obsidian_rail"):
        if not collapsed:
            with st.container(
                key="rail_header_row",
                horizontal=True,
                horizontal_alignment="distribute",
                vertical_alignment="center",
            ):
                st.html(
                    """
                    <div class="rail-header">
                      <div class="rail-title">Fungsi Potongan</div>
                      <div class="rail-subtitle">Analisis Kekontinuan</div>
                    </div>
                    """
                )
                st.button(
                    "",
                    key="btn_toggle_sidebar",
                    icon=":material/left_panel_close:",
                    help="Ciutkan sidebar",
                    on_click=_toggle_sidebar,
                )
        else:
            with st.container(
                key="rail_header_row_collapsed",
                horizontal=True,
                horizontal_alignment="center",
                vertical_alignment="center",
            ):
                st.button(
                    "",
                    key="btn_toggle_sidebar",
                    icon=":material/left_panel_open:",
                    help="Perluas sidebar",
                    on_click=_toggle_sidebar,
                )

        nav_key = "sidebar_nav_collapsed" if collapsed else "sidebar_nav"
        with st.container(key=nav_key):
            for item in NAV_ITEMS:
                st.button(
                    "" if collapsed else item["label"],
                    key=f"nav_{item['id']}",
                    icon=item["icon"],
                    help=item["label"] if collapsed else None,
                    type="primary" if active_section == item["id"] else "secondary",
                    width="stretch",
                    on_click=_set_section,
                    args=(item["id"],),
                )

        if not collapsed:
            st.html('<div class="sidebar-spacer"></div>')
            with st.container(key="sidebar_formula_card"):
                if result is not None:
                    a_str = html.escape(result.a_display)
                    pill_cls = "pill-pass-light" if result.is_continuous else "pill-fail-light"
                    pill_text = "Kontinu" if result.is_continuous else "Tak Kontinu"
                    st.html(
                        f"""
                        <div class="sidebar-formula-head">
                          <span class="sidebar-formula-label">Pratinjau Rumus</span>
                          <span class="status-pill {pill_cls}">{pill_text}</span>
                        </div>
                        """
                    )
                    with st.container(key="sidebar_formula_box"):
                        st.latex(result.piecewise_latex)
                    st.html(f'<div class="sidebar-joint-note">Titik sambung <b>x = {a_str}</b></div>')
                    st.button(
                        "Buka Langkah Hitung",
                        key="btn_open_steps",
                        width="stretch",
                        on_click=_set_section,
                        args=("langkah",),
                    )
                else:
                    st.html(
                        """
                        <div class="sidebar-formula-head">
                          <span class="sidebar-formula-label">Pratinjau Rumus</span>
                          <span class="status-pill pill-fail-light">Periksa Input</span>
                        </div>
                        <div class="sidebar-formula-box-empty">
                          Lengkapi seluruh rumus fungsi valid untuk melihat notasi <i>f</i>(<i>x</i>).
                        </div>
                        """
                    )
                    st.button(
                        "Pilih Preset Kasus Uji",
                        key="btn_open_steps",
                        width="stretch",
                        on_click=_set_section,
                        args=("preset",),
                    )


def _render_top_header() -> None:
    nav = NAV_BY_ID[st.session_state["active_section"]]
    st.html(
        f"""
        <div class="canvas-header-wrap">
          <h1 class="canvas-title">{html.escape(nav['title'])}</h1>
          <div class="canvas-subtitle">{html.escape(nav['subtitle'])}</div>
        </div>
        """
    )


def _render_invalid_input_card(parsed_map: dict[str, ParsedParam]) -> None:
    items_html: list[str] = []
    for key, parsed in parsed_map.items():
        if parsed.error:
            items_html.append(
                f"<li><b>{html.escape(FIELD_LABELS[key])}:</b> {html.escape(parsed.error)}</li>"
            )

    st.html(
        f"""
        <div class="error-panel-card">
          <span class="status-pill pill-fail">Rumus Perlu Diperbaiki</span>
          <h2 class="card-heading" style="margin-top:10px;">Rumus fungsi belum valid</h2>
          <p class="card-sub">Perbaiki kolom berikut agar perhitungan limit, grafik, dan tabel pendekatan dapat dijalankan:</p>
          <ul class="error-panel-list">
            {''.join(items_html)}
          </ul>
        </div>
        """
    )


def _render_verdict_card(result: ContinuityResult) -> None:
    a_str = html.escape(result.a_display)
    fa_str = "Tak terdefinisi" if result.f_a is None else html.escape(format_number(result.f_a))
    left_str = "Tidak ada" if result.left_limit is None else html.escape(format_number(result.left_limit))
    right_str = "Tidak ada" if result.right_limit is None else html.escape(format_number(result.right_limit))

    pill_cls = "pill-pass" if result.is_continuous else "pill-fail"
    pill_text = "Kontinu" if result.is_continuous else "Tidak Kontinu"
    verdict_title = (
        f"KONTINU di x = {a_str}" if result.is_continuous else f"TIDAK KONTINU di x = {a_str}"
    )
    cap_icon = "✓" if result.is_continuous else "!"
    cap_icon_color = "#34d399" if result.is_continuous else "#fca5a5"

    checks = [
        (f"f({a_str}) terdefinisi", result.criteria.is_defined),
        ("Limit kiri = kanan", result.criteria.limits_equal),
        (f"f({a_str}) = nilai limit", result.criteria.equals_value),
    ]
    checks_html = []
    for label, passed in checks:
        icon_cls = "check-icon-ok" if passed else "check-icon-fail"
        icon_char = "✓" if passed else "✕"
        state_text = "Terpenuhi" if passed else "Gagal"
        checks_html.append(
            f"""
            <div class="verdict-check-item">
              <span class="{icon_cls}">{icon_char}</span>
              <div>
                <span class="check-title">{state_text}</span>
                <span class="check-desc">{html.escape(label)}</span>
              </div>
            </div>
            """
        )

    with st.container(key="verdict_card"):
        st.html(
            f"""
            <div class="verdict-top-cap">
              <div class="verdict-top-row">
                <span class="verdict-kicker">
                  <span style="color:{cap_icon_color};font-weight:700;">{cap_icon}</span>
                  <span>Kesimpulan Kekontinuan</span>
                </span>
                <span class="status-pill {pill_cls}">{pill_text}</span>
              </div>
              <h2 class="verdict-heading">{verdict_title}</h2>
              <p class="verdict-reason">{html.escape(result.reason)}</p>
            </div>
            <div class="verdict-inset-panel">
              <div class="verdict-kpi-grid">
                <div class="verdict-kpi-box">
                  <span class="verdict-kpi-label">Nilai <i>f</i>({a_str})</span>
                  <span class="verdict-kpi-val val-right">{fa_str}</span>
                </div>
                <div class="verdict-kpi-box">
                  <span class="verdict-kpi-label">Limit Kiri</span>
                  <span class="verdict-kpi-val val-left">{left_str}</span>
                </div>
                <div class="verdict-kpi-box">
                  <span class="verdict-kpi-label">Limit Kanan</span>
                  <span class="verdict-kpi-val val-right">{right_str}</span>
                </div>
              </div>
              <div class="verdict-check-grid">
                {''.join(checks_html)}
              </div>
            </div>
            """
        )
        with st.container(key="verdict_actions", horizontal=True, gap="small"):
            st.button(
                "Preset Berikutnya",
                key="btn_next_preset",
                icon=":material/arrow_forward:",
                width="stretch",
                on_click=_next_preset,
            )
            st.button(
                "Reset Default",
                key="btn_reset_default",
                icon=":material/restart_alt:",
                width="stretch",
                on_click=_reset_default,
            )


def _render_root_builder_popover() -> None:
    with st.popover(
        "√ Akar",
        key="pop_root_builder",
        help="Susun bentuk akar pangkat n dan sisipkan ke rumus fungsi",
    ):
        st.html(
            """
            <div style="font-size:0.9rem;font-weight:600;color:var(--text-primary);margin-bottom:2px;">
              Pembuat Bentuk Akar
            </div>
            <div style="font-size:0.76rem;color:var(--text-secondary);margin-bottom:8px;">
              Pilih tujuan, pengali, pangkat akar (n), dan isi dalam akar (bisa pakai variabel x).
            </div>
            """
        )
        target = st.segmented_control(
            "Masukkan ke",
            options=["Cabang Kiri", "Cabang Kanan", "Titik a"],
            default="Cabang Kiri",
            key="rb_target",
        )
        if not target:
            target = "Cabang Kiri"

        with st.container(key="rb_fields_row", horizontal=True, gap="small"):
            coeff = st.number_input("Pengali", value=1.0, step=1.0, format="%g", key="rb_coeff")
            degree = st.number_input(
                "Pangkat (n)", min_value=2, max_value=10, value=2, step=1, key="rb_degree"
            )
            radicand_raw = st.text_input(
                "Dalam akar", value="x + 2", placeholder="x + 2 atau 3", key="rb_radicand_text"
            )

        expr_text = build_root_expression_text(float(coeff), int(degree), radicand_raw)
        if target == "Titik a":
            parsed_preview = parse_math_expression(expr_text)
        else:
            parsed_preview = parse_function_expression(expr_text)

        if parsed_preview.error:
            st.html(
                f'<div class="param-error-msg" style="margin-top:4px;">{html.escape(parsed_preview.error)}</div>'
            )
        else:
            with st.container(key="rb_preview_box"):
                st.latex(parsed_preview.display_latex)

        with st.container(key="rb_actions_row", horizontal=True, gap="small"):
            st.button(
                "+ Tambah",
                key="btn_append_root",
                type="primary",
                disabled=parsed_preview.error is not None,
                width="stretch",
                on_click=_apply_root_builder,
                args=(expr_text,),
                kwargs={"mode": "append"},
            )
            st.button(
                "Ganti",
                key="btn_replace_root",
                type="secondary",
                disabled=parsed_preview.error is not None,
                width="stretch",
                on_click=_apply_root_builder,
                args=(expr_text,),
                kwargs={"mode": "replace"},
            )


def _render_expr_field(
    title_html: str,
    title_cls: str,
    label: str,
    state_key: str,
    placeholder: str,
    parsed: ParsedParam,
) -> None:
    st.html(f'<div class="param-fieldset-title {title_cls}">{title_html}</div>')
    st.text_input(
        label,
        key=state_key,
        placeholder=placeholder,
        label_visibility="collapsed",
        on_change=_on_manual_expr_change,
    )
    if parsed.error:
        st.html(f'<div class="param-error-msg">{html.escape(parsed.error)}</div>')
    elif (
        parsed.is_expression
        and parsed.display_text
        and parsed.display_text != parsed.raw.strip()
    ):
        st.html(f'<div class="param-eval-hint">→ {html.escape(parsed.display_text)}</div>')


def _render_function_panel(parsed_map: dict[str, ParsedParam]) -> None:
    with st.container(key="param_card"):
        with st.container(
            key="param_head_row",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.html(
                """
                <div>
                  <h2 class="card-heading">Definisi Fungsi Potongan</h2>
                  <p class="card-sub">Ketik rumus bebas cabang kiri dan kanan (mis. 3x^2 + 16, (x+5)^3, √(x+2)).</p>
                </div>
                """
            )
            with st.container(key="param_head_actions", horizontal=True, gap="small"):
                _render_root_builder_popover()
                st.button(
                    "Contoh √",
                    key="btn_root_example",
                    help="Muat contoh kontinu √(x + 2) dan x di a = 2",
                    on_click=_load_root_example,
                )
                st.button(
                    "Reset",
                    key="btn_clear_inputs",
                    icon=":material/restart_alt:",
                    on_click=_reset_default,
                )

        st.html('<div class="card-divider"></div>')

        _render_expr_field(
            "Cabang Kiri: <i>f</i><sub>1</sub>(<i>x</i>) (jika <i>x</i> &lt; <i>a</i>)",
            "fieldset-left",
            "Rumus cabang kiri",
            "expr_left",
            "Contoh: 3x^2 + 16 atau (x + 4)^3",
            parsed_map["left"],
        )
        _render_expr_field(
            "Cabang Kanan: <i>f</i><sub>2</sub>(<i>x</i>) (jika <i>x</i> &ge; <i>a</i>)",
            "fieldset-right",
            "Rumus cabang kanan",
            "expr_right",
            "Contoh: x^2 - 1 atau 8",
            parsed_map["right"],
        )
        _render_expr_field(
            "Titik Sambung (<i>a</i>)",
            "fieldset-joint",
            "Titik sambung a",
            "expr_a",
            "Contoh: 2, -2, atau √2",
            parsed_map["a"],
        )

        st.html(
            """
            <div class="param-syntax-note">
              Tip: Klik <b>√ Akar</b> untuk menyisipkan akar pangkat <i>n</i>, atau ketik langsung seperti <code>3x^2 + 16</code>, <code>(x+5)^3</code>, <code>|x-1|</code>, <code>√(x+2)</code>.
            </div>
            """
        )

    with st.container(key="preset_list_card"):
        st.html(
            """
            <h3 class="card-heading">Preset Kasus Uji</h3>
            <p class="card-sub" style="margin-bottom:10px;">Muat contoh soal dengan satu klik untuk membandingkan hasil.</p>
            """
        )
        active_id = st.session_state.get("active_preset_id")
        for preset in PRESETS:
            is_active = active_id == preset.id
            st.button(
                f"{preset.name}  ·  {preset.summary}",
                key=f"list_{preset.id}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=load_preset,
                args=(preset.id,),
            )


def _build_plotly_figure(result: ContinuityResult, *, expanded: bool = False) -> go.Figure:
    assert result.left_tree is not None and result.right_tree is not None
    a_val = result.a_value
    a_str = result.a_display
    plot_data = generate_plot_data_from_trees(
        result.left_tree, result.right_tree, a_val, half_span=5.0, num_points=300
    )

    palette = {
        "bg": "#1c1a18",
        "grid": "#322f2b",
        "zero": "#8c867e",
        "text": "#f7f6f4",
        "left": "#8ab4f8",
        "right": "#34d399",
        "guide": "#c4c0b9",
    }

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=plot_data["x_left"],
            y=plot_data["y_left"],
            mode="lines",
            name=f"Cabang kiri (x < {a_str})",
            line={"color": palette["left"], "width": 3},
            connectgaps=False,
            hovertemplate="x: %{x:.4f}<br>f(x): %{y:.4f}<extra>Cabang Kiri</extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=plot_data["x_right"],
            y=plot_data["y_right"],
            mode="lines",
            name=f"Cabang kanan (x ≥ {a_str})",
            line={"color": palette["right"], "width": 3},
            connectgaps=False,
            hovertemplate="x: %{x:.4f}<br>f(x): %{y:.4f}<extra>Cabang Kanan</extra>",
        )
    )

    if result.left_limit is not None:
        left_lim_str = format_number(result.left_limit)
        fig.add_trace(
            go.Scatter(
                x=[a_val],
                y=[result.left_limit],
                mode="markers",
                name=f"Batas kiri ({a_str}, {left_lim_str})",
                marker={
                    "size": 13,
                    "color": palette["bg"],
                    "line": {"color": palette["left"], "width": 3},
                },
                hovertemplate=f"Batas x → {a_str}⁻<br>Nilai: {left_lim_str}<extra>Lingkaran berlubang</extra>",
            )
        )

    if result.f_a is not None:
        fa_str = format_number(result.f_a)
        fig.add_trace(
            go.Scatter(
                x=[a_val],
                y=[result.f_a],
                mode="markers",
                name=f"Nilai eksak f({a_str}) = {fa_str}",
                marker={"size": 9, "color": palette["right"]},
                hovertemplate=f"f({a_str}) = {fa_str}<extra>Titik penuh</extra>",
            )
        )

    fig.update_layout(
        height=470 if expanded else 375,
        paper_bgcolor=palette["bg"],
        plot_bgcolor=palette["bg"],
        font={"family": "Inter, sans-serif", "color": palette["text"], "size": 12},
        margin={"t": 34, "r": 18, "b": 44, "l": 48},
        hovermode="closest",
        transition={"duration": 360, "easing": "cubic-in-out"},
        uirevision=f"{a_str}-{st.session_state['graph_revision']}",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 11},
        },
        hoverlabel={
            "bgcolor": palette["bg"],
            "bordercolor": palette["grid"],
            "font": {"color": palette["text"], "size": 12, "family": "Inter, sans-serif"},
        },
        xaxis={
            "title": {"text": "x"},
            "range": plot_data["x_range"],
            "gridcolor": palette["grid"],
            "zerolinecolor": palette["zero"],
            "zerolinewidth": 1.5,
        },
        yaxis={
            "title": {"text": "f(x)"},
            "range": plot_data["y_range"],
            "gridcolor": palette["grid"],
            "zerolinecolor": palette["zero"],
            "zerolinewidth": 1.5,
        },
        shapes=[
            {
                "type": "line",
                "xref": "x",
                "yref": "paper",
                "x0": a_val,
                "x1": a_val,
                "y0": 0,
                "y1": 1,
                "line": {"color": palette["guide"], "width": 1.5, "dash": "dash"},
            }
        ],
        annotations=[
            {
                "x": a_val,
                "y": 0.96,
                "xref": "x",
                "yref": "paper",
                "text": f"x = {a_str}",
                "showarrow": False,
                "xanchor": "left",
                "xshift": 6,
                "font": {"size": 12, "color": palette["text"]},
                "bgcolor": palette["bg"],
                "bordercolor": palette["grid"],
                "borderwidth": 1,
                "borderpad": 3,
            }
        ],
    )
    return fig


def _render_graph_card(result: ContinuityResult, *, expanded: bool = False) -> None:
    a_str = html.escape(result.a_display)
    with st.container(key="graph_card"):
        with st.container(
            key="graph_head_row",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.html(
                f"""
                <div>
                  <h2 class="card-heading">Grafik Cabang Fungsi Potongan di Sekitar <i>x</i> = {a_str}</h2>
                  <p class="card-sub">Lingkaran berlubang menandai batas kiri (<i>x</i> &lt; {a_str}) dan titik penuh menandai nilai eksak <i>f</i>({a_str}).</p>
                </div>
                """
            )
            st.button(
                "Reset tampilan grafik",
                key="btn_reset_graph",
                icon=":material/refresh:",
                on_click=_reset_graph,
            )

        fig = _build_plotly_figure(result, expanded=expanded)
        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config={
                "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
            },
        )


def _render_steps_card(result: ContinuityResult) -> None:
    a_str = html.escape(result.a_display)
    with st.container(key="steps_card"):
        st.html(
            f"""
            <h2 class="card-heading">Langkah Perhitungan Nilai Fungsi dan Limit Satu Sisi</h2>
            <p class="card-sub">Evaluasi nilai fungsi dan limit satu sisi di <i>x</i> = <span class="font-mono-num" style="font-weight:600;color:var(--text-primary);">{a_str}</span> (otomatis memakai pemfaktoran atau kali sekawan untuk bentuk tak tentu 0/0).</p>
            """
        )
        for idx, item in enumerate(result.step_items):
            color_var = "var(--branch-left)" if item["branch"] == "left" else "var(--branch-right)"
            method_label = item.get("method_label", "")
            explanation = item.get("explanation", "")
            is_algebraic_method = method_label in {
                "Pemfaktoran",
                "Kali sekawan",
                "Kali sekawan & Pemfaktoran",
                "Aturan L'Hôpital",
                "Definisi nilai mutlak",
            }
            method_badge_html = (
                f'<span class="step-method-badge{" step-method-algebraic" if is_algebraic_method else ""}">{html.escape(method_label)}</span>'
                if method_label
                else ""
            )
            explanation_html = (
                f'<div class="step-method-note">{html.escape(explanation)}</div>'
                if explanation
                else ""
            )
            with st.container(key=f"step_box_{idx}"):
                st.html(
                    f"""
                    <div class="step-item-head">
                      <span class="step-item-title">{html.escape(item['title'])}</span>
                      <div class="step-badges-group">
                        {method_badge_html}
                        <span class="step-rule-badge">{html.escape(item['rule_note'])}</span>
                      </div>
                    </div>
                    {explanation_html}
                    """
                )
                with st.container(key=f"step_latex_{idx}"):
                    st.latex(item["latex"])
                st.html(
                    f"""
                    <div class="step-result-line">
                      Hasil akhir:
                      <code class="step-result-chip" style="color:{color_var};">{html.escape(item['result_formatted'])}</code>
                    </div>
                    """
                )


def _render_approach_table_card(result: ContinuityResult) -> None:
    a_str = html.escape(result.a_display)
    rows_html: list[str] = []
    for row in result.approach_table:
        if row.side_key == "center":
            row_cls = ' class="row-center"'
            pos_cls = ""
            dot_cls = "dot-right"
        elif row.side_key == "left":
            row_cls = ""
            pos_cls = ' class="pos-left"'
            dot_cls = "dot-left"
        else:
            row_cls = ""
            pos_cls = ' class="pos-right"'
            dot_cls = "dot-right"

        rows_html.append(
            f"""
            <tr{row_cls}>
              <td{pos_cls}><span class="branch-dot {dot_cls}"></span>{html.escape(row.side_label)}</td>
              <td class="font-mono-num">{html.escape(row.delta_label)}</td>
              <td class="font-mono-num">{html.escape(row.x_formatted)}</td>
              <td class="font-mono-num">{format_pretty_html(row.rule_label)}</td>
              <td class="font-mono-num" style="font-weight:600;">{html.escape(row.fx_formatted)}</td>
            </tr>
            """
        )

    st.html(
        f"""
        <div class="approach-card">
          <h2 class="card-heading">Tabel Pendekatan Numerik di Sekitar <i>x</i> = {a_str}</h2>
          <p class="card-sub">Evaluasi nilai fungsi pada 3 titik sisi kiri, titik sambung <i>x</i> = {a_str}, dan 3 titik sisi kanan.</p>
          <div class="table-wrapper">
            <table class="approach-table">
              <thead>
                <tr>
                  <th>Posisi</th>
                  <th>Titik</th>
                  <th>Nilai x</th>
                  <th>Aturan</th>
                  <th>Nilai f(x)</th>
                </tr>
              </thead>
              <tbody>
                {''.join(rows_html)}
              </tbody>
            </table>
          </div>
        </div>
        """
    )


def _render_preset_gallery_view() -> None:
    active_id = st.session_state.get("active_preset_id")
    verifications = [verify_preset(preset) for preset in PRESETS]
    passed_count = sum(1 for item in verifications if item["passed"])

    st.html(
        f"""
        <div class="approach-card" style="margin-bottom:18px;">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">
            <div>
              <h2 class="card-heading">Galeri Preset Kasus Uji Wajib</h2>
              <p class="card-sub">Klik salah satu kartu preset di bawah untuk memuat rumus dan langsung membuka ringkasan analisisnya.</p>
            </div>
            <span class="status-pill pill-pass">{passed_count}/{len(PRESETS)} Verifikasi Lulus</span>
          </div>
        </div>
        """
    )

    for row_start in range(0, len(verifications), 2):
        with st.container(key=f"gallery_row_{row_start}", horizontal=True, gap="medium"):
            for offset in range(2):
                idx = row_start + offset
                if idx >= len(verifications):
                    continue
                item = verifications[idx]
                preset = item["preset"]
                res = item["result"]
                is_selected = active_id == preset.id
                pill_cls = "pill-pass" if res and res.is_continuous else "pill-fail"
                pill_text = "Kontinu" if res and res.is_continuous else "Tidak Kontinu"
                card_key = f"gallery_card_{'active_' if is_selected else ''}{preset.id}"
                fa_text = format_number(res.f_a) if res and res.f_a is not None else "-"

                with st.container(key=card_key):
                    st.html(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                          <span style="font-size:1rem;font-weight:600;color:var(--text-primary);">{html.escape(preset.name)}</span>
                          <span class="status-pill {pill_cls}">{pill_text}</span>
                        </div>
                        <div class="preset-params-mono">
                          a = {html.escape(preset.spec.a_expr)} &nbsp;·&nbsp; f(a) = {html.escape(fa_text)}
                        </div>
                        """
                    )
                    if res is not None:
                        with st.container(key=f"gallery_latex_{idx}"):
                            st.latex(res.piecewise_latex)
                    with st.container(key=f"gallery_use_wrap_{idx}"):
                        st.button(
                            "Sedang Aktif (Lihat Ringkasan)" if is_selected else "Gunakan Preset Ini",
                            key=f"btn_gallery_use_{preset.id}",
                            type="primary" if is_selected else "secondary",
                            width="stretch",
                            on_click=load_preset,
                            args=(preset.id, "ringkasan"),
                        )


def main() -> None:
    _init_session_state()
    _inject_styles()
    result, parsed_map = analyze_piecewise(
        str(st.session_state["expr_left"]),
        str(st.session_state["expr_right"]),
        str(st.session_state["expr_a"]),
    )

    collapsed = bool(st.session_state["sidebar_collapsed"])
    rail_ratio = [0.065, 0.935] if collapsed else [0.23, 0.77]
    col_rail, col_canvas = st.columns(rail_ratio, gap="medium")

    with col_rail:
        _render_sidebar_rail(result)

    with col_canvas:
        with st.container(key="floating_canvas"):
            _render_top_header()

            section = st.session_state["active_section"]
            if section == "ringkasan":
                with st.container(key="summary_split_row", horizontal=True, gap="large"):
                    with st.container(key="summary_left_col"):
                        if result is not None:
                            _render_verdict_card(result)
                        _render_function_panel(parsed_map)
                    with st.container(key="summary_right_col"):
                        if result is not None:
                            _render_graph_card(result, expanded=False)
                            _render_steps_card(result)
                            _render_approach_table_card(result)
                        else:
                            _render_invalid_input_card(parsed_map)
            elif section == "langkah":
                if result is not None:
                    _render_verdict_card(result)
                    _render_steps_card(result)
                else:
                    _render_invalid_input_card(parsed_map)
            elif section == "grafik":
                with st.container(key="grafik_split_row", horizontal=True, gap="large"):
                    with st.container(key="grafik_left_col"):
                        _render_function_panel(parsed_map)
                    with st.container(key="grafik_right_col"):
                        if result is not None:
                            _render_graph_card(result, expanded=True)
                            _render_verdict_card(result)
                        else:
                            _render_invalid_input_card(parsed_map)
            elif section == "tabel":
                if result is not None:
                    _render_verdict_card(result)
                    _render_approach_table_card(result)
                else:
                    _render_invalid_input_card(parsed_map)
            else:
                _render_preset_gallery_view()

            st.html(
                """
                <div class="canvas-footer">
                  Model fungsi potongan: <i>f</i>(<i>x</i>) = <i>f</i><sub>1</sub>(<i>x</i>) jika <i>x</i> &lt; <i>a</i>, dan <i>f</i>(<i>x</i>) = <i>f</i><sub>2</sub>(<i>x</i>) jika <i>x</i> &ge; <i>a</i>. Perbandingan nilai menggunakan toleransi numerik 1e-9.
                </div>
                """
            )


if __name__ == "__main__":
    main()
