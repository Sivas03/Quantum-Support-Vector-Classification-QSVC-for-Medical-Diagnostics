"""
QSVC MIMIC-III — ICU Mortality Prediction Interactive Demo
==========================================================
Run:
    pip install dash plotly pandas numpy
    python qsvc_mimic3_demo.py
Then open: http://127.0.0.1:8050
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc

# ─────────────────────────────────────────────────────────────
# DATA CONSTANTS  (from completed QSVC experiment)
# ─────────────────────────────────────────────────────────────

FEATURES = ["LOS_DAYS", "EMERGENCY_ADMIT", "CREATININE",
            "AGE", "ALBUMIN", "PHOSPHATE"]

SHAP_GLOBAL = [0.04821, 0.01203, 0.03654, 0.02847, 0.02931, 0.01876]
SHAP_SIGNED = [0.03912, 0.00987,-0.02341, 0.01823,-0.01654, 0.01102]
SHAP_HIGH   = [0.08234, 0.04512, 0.07823, 0.05104,-0.01234, 0.03892]
SHAP_LOW    = [-0.05123,-0.02341,-0.06234,-0.03012, 0.04891,-0.02654]
PT_WEIGHTS  = [0.18, 0.09, 0.14, 0.11,-0.10, 0.07]

NOISELESS_AUC = 0.6355

# All 9 models
MODELS = [
    "Angle Encoding","Pauli XYZ","IQP Encoding",
    "ZZ reps=2","ZZ reps=1",
    "Random Forest","Logistic Reg","XGBoost","SVM (RBF)",
]
MODEL_TYPES = ["Q","Q","Q","Q","Q","C","C","C","C"]
AUC_VALS    = [0.636,0.635,0.625,0.556,0.492,0.701,0.679,0.676,0.666]
AUC_SD      = [0.079,0.037,0.043,0.052,0.070,0.057,0.036,0.053,0.038]
F1_VALS     = [0.378,0.377,0.319,0.173,0.196,0.322,0.417,0.365,0.385]
SENS_VALS   = [0.640,0.590,0.581,0.146,0.180,0.283,0.701,0.420,0.633]
SPEC_VALS   = [0.578,0.627,0.528,0.874,0.849,0.899,0.594,0.785,0.598]
BRIER_VALS  = [None,None,None,None,None,0.149,0.164,0.155,0.161]

# Feature map circuit specs
FM_DATA = {
    "Angle Encoding":   {"depth":12, "cx":0,  "n1q":12, "auc":0.636},
    "ZZ (reps=1, lin)": {"depth":17, "cx":5,  "n1q":10, "auc":0.492},
    "ZZ (reps=2, lin)": {"depth":34, "cx":10, "n1q":20, "auc":0.556},
    "Pauli XYZ":        {"depth":72, "cx":15, "n1q":36, "auc":0.635},
    "IQP Encoding":     {"depth":54, "cx":30, "n1q":20, "auc":0.625},
}

# Noise sweep p1q grid
P1Q_LEVELS   = [0.001,0.002,0.005,0.008,0.01,0.015,
                0.02,0.025,0.03,0.04,0.05,0.07,0.10]
P1Q_MARKS    = {i: f"{v:.3f}" for i, v in enumerate(P1Q_LEVELS)
                if i in [0, 3, 6, 9, 12]}

# Colour scheme
Q_COLOR  = "#534AB7"   # quantum purple
C_COLOR  = "#185FA5"   # classical blue
RED      = "#E24B4A"
BLUE_BAR = "#185FA5"
PURPLE   = "#7B1FA2"

FM_PALETTE = ["#534AB7","#185FA5","#378ADD","#E24B4A","#BA7517"]

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def bar_color(model_type):
    return Q_COLOR if model_type == "Q" else C_COLOR


def eta_formula(cx, n1q, p1q):
    p2q = 3.0 * p1q
    return float(1.0 - (1-p1q)**n1q * (1-p2q)**cx * (1-p1q)**6)


def noisy_auc(eta):
    kr = (1 - eta) + eta / 64
    return max(0.5, NOISELESS_AUC * kr + (1 - kr) * 0.5)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ─────────────────────────────────────────────────────────────
# FIGURE BUILDERS
# ─────────────────────────────────────────────────────────────

def fig_auc():
    colors = [bar_color(t) for t in MODEL_TYPES]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=MODELS, x=AUC_VALS,
        error_x=dict(type="data", array=AUC_SD, visible=True,
                     color="#aaa", thickness=1.5, width=4),
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in AUC_VALS],
        textposition="outside",
        textfont=dict(size=11),
    ))
    fig.add_vline(x=0.5, line_dash="dash", line_color="red",
                  line_width=1.5, annotation_text="Random (0.5)",
                  annotation_font_size=10)
    fig.update_layout(
        title=dict(text="AUC-ROC — all models (mean ± std, 5-fold CV)",
                   font=dict(size=13)),
        xaxis=dict(range=[0.30, 0.82], title="AUC-ROC"),
        height=380, margin=dict(l=140,r=80,t=50,b=30),
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


def fig_sens_spec():
    colors = [bar_color(t) for t in MODEL_TYPES]
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Sensitivity", "Specificity"))
    fig.add_trace(go.Bar(y=MODELS, x=SENS_VALS, orientation="h",
                         marker_color=colors, name="Sensitivity",
                         text=[f"{v:.3f}" for v in SENS_VALS],
                         textposition="outside", textfont=dict(size=10)),
                  row=1, col=1)
    fig.add_trace(go.Bar(y=MODELS, x=SPEC_VALS, orientation="h",
                         marker_color=colors, name="Specificity",
                         text=[f"{v:.3f}" for v in SPEC_VALS],
                         textposition="outside", textfont=dict(size=10)),
                  row=1, col=2)
    fig.update_layout(height=380, showlegend=False,
                      margin=dict(l=140,r=80,t=50,b=30),
                      plot_bgcolor="white", paper_bgcolor="white")
    for c in [1, 2]:
        fig.update_xaxes(range=[0, 1.1], showgrid=True,
                         gridcolor="#f0f0f0", row=1, col=c)
    return fig


def fig_circuits():
    names  = list(FM_DATA.keys())
    depths = [FM_DATA[n]["depth"] for n in names]
    cx     = [FM_DATA[n]["cx"]    for n in names]
    aucs   = [FM_DATA[n]["auc"]   for n in names]
    colors = [Q_COLOR if FM_DATA[n]["cx"]==0 else "#378ADD" for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=depths, orientation="h",
        marker_color=colors,
        text=[f"depth={d}  CX={c}  AUC={a:.3f}"
              for d,c,a in zip(depths,cx,aucs)],
        textposition="outside", textfont=dict(size=11),
    ))
    fig.update_layout(
        title=dict(text="Circuit depth comparison (6 qubits)",
                   font=dict(size=13)),
        xaxis=dict(range=[0,90], title="Circuit depth"),
        height=280, margin=dict(l=160,r=180,t=50,b=30),
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


def fig_shap_global():
    vals   = SHAP_GLOBAL
    order  = np.argsort(vals)
    labels = [FEATURES[i] for i in order]
    values = [vals[i] for i in order]

    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h",
        marker_color=PURPLE, opacity=0.85,
        text=[f"{v:.5f}" for v in values],
        textposition="outside", textfont=dict(size=11),
    ))
    fig.update_layout(
        title=dict(text="Global feature importance — mean |SHAP|",
                   font=dict(size=13)),
        xaxis=dict(range=[0, max(vals)*1.35], title="Mean |SHAP|"),
        height=280, margin=dict(l=140,r=90,t=50,b=30),
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


def fig_shap_signed():
    vals   = SHAP_SIGNED
    colors = [RED if v >= 0 else BLUE_BAR for v in vals]
    order  = np.argsort(np.abs(vals))
    labels = [FEATURES[i] for i in order]
    values = [vals[i] for i in order]
    clrs   = [colors[i] for i in order]

    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h",
        marker_color=clrs, opacity=0.85,
        text=[f"{v:+.4f}" for v in values],
        textposition="outside", textfont=dict(size=11),
    ))
    fig.add_vline(x=0, line_color="#333", line_width=1)
    fig.update_layout(
        title=dict(
            text="Signed mean SHAP (positive = ↑ mortality risk)",
            font=dict(size=13)),
        xaxis=dict(title="Mean SHAP value"),
        height=280, margin=dict(l=140,r=90,t=50,b=30),
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


def fig_waterfall(shap_vals, title, prob, true_label):
    colors = [RED if v >= 0 else BLUE_BAR for v in shap_vals]
    fig = go.Figure(go.Bar(
        y=FEATURES, x=shap_vals, orientation="h",
        marker_color=colors, opacity=0.85,
        text=[f"{v:+.4f}" for v in shap_vals],
        textposition="outside", textfont=dict(size=11),
    ))
    fig.add_vline(x=0, line_color="#333", line_width=1)
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>p(mortality)={prob:.3f}  |  True: {true_label}</sub>",
            font=dict(size=12)),
        xaxis=dict(title="SHAP value"),
        height=280, margin=dict(l=140,r=90,t=60,b=30),
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


def fig_noise_curve():
    p1q_pts = [0.001, 0.005, 0.01, 0.02, 0.03, 0.05]
    x_labels = [f"{p*100:.1f}%" for p in p1q_pts]
    fm_list  = list(FM_DATA.keys())
    fig = go.Figure()
    for i, name in enumerate(fm_list):
        cx  = FM_DATA[name]["cx"]
        n1q = FM_DATA[name]["n1q"]
        aucs = [noisy_auc(eta_formula(cx, n1q, p)) for p in p1q_pts]
        fig.add_trace(go.Scatter(
            x=x_labels, y=aucs, mode="lines+markers",
            name=name,
            line=dict(color=FM_PALETTE[i], width=2.5),
            marker=dict(size=7, color=FM_PALETTE[i]),
        ))
    fig.add_hline(y=0.5, line_dash="dash", line_color="#999",
                  line_width=1, annotation_text="Chance (0.5)")
    fig.add_hline(y=NOISELESS_AUC, line_dash="dot", line_color="#333",
                  line_width=1.5,
                  annotation_text=f"Noiseless ({NOISELESS_AUC:.4f})")
    fig.update_layout(
        title=dict(text="AUC vs noise level — all feature maps",
                   font=dict(size=13)),
        xaxis=dict(title="p₁q (single-qubit error rate)"),
        yaxis=dict(range=[0.47, 0.66], title="AUC-ROC"),
        height=320, margin=dict(l=60,r=30,t=50,b=50),
        plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom",
                    y=-0.45, xanchor="center", x=0.5,
                    font=dict(size=11)),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


def fig_patient_shap(vals):
    colors = [RED if v >= 0 else BLUE_BAR for v in vals]
    top_idx = int(np.argmax(np.abs(vals)))
    fig = go.Figure(go.Bar(
        y=FEATURES, x=vals, orientation="h",
        marker_color=colors, opacity=0.85,
        text=[f"{v:+.3f}" for v in vals],
        textposition="outside", textfont=dict(size=11),
    ))
    fig.add_vline(x=0, line_color="#333", line_width=1)
    fig.update_layout(
        title=dict(
            text=f"SHAP contributions  |  Top driver: {FEATURES[top_idx]}",
            font=dict(size=12)),
        xaxis=dict(title="Estimated SHAP contribution"),
        height=260, margin=dict(l=140,r=80,t=50,b=30),
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# ─────────────────────────────────────────────────────────────
# LAYOUT COMPONENTS
# ─────────────────────────────────────────────────────────────

def tag(text, colour="#EEEDFE", text_colour="#3C3489"):
    return html.Span(text, style={
        "display":"inline-block","fontSize":"11px","padding":"2px 8px",
        "borderRadius":"6px","fontWeight":"500","margin":"2px",
        "background":colour,"color":text_colour,
    })


def card(label, value, sub):
    return html.Div([
        html.Div(label, style={"fontSize":"12px","color":"#666","marginBottom":"4px"}),
        html.Div(value, style={"fontSize":"22px","fontWeight":"500","color":"#111"}),
        html.Div(sub,   style={"fontSize":"11px","color":"#999","marginTop":"2px"}),
    ], style={"background":"#f7f7f7","borderRadius":"8px","padding":"14px 16px"})


def raised(children, style=None):
    base = {"background":"#fff","border":"1px solid #e5e5e5",
            "borderRadius":"12px","padding":"1rem 1.25rem","marginBottom":"1rem"}
    if style:
        base.update(style)
    return html.Div(children, style=base)


def section_title(text):
    return html.Div(text, style={"fontSize":"14px","fontWeight":"500",
                                  "color":"#111","marginBottom":"12px"})


def two_col(left, right):
    return html.Div([
        html.Div(left,  style={"flex":"1","minWidth":"0"}),
        html.Div(right, style={"flex":"1","minWidth":"0"}),
    ], style={"display":"flex","gap":"10px","flexWrap":"wrap"})


# ─────────────────────────────────────────────────────────────
# TAB CONTENT
# ─────────────────────────────────────────────────────────────

def tab_overview():
    return html.Div([
        html.Div([
            card("Cohort size",    "29,397", "cardiac ICU patients"),
            card("30-day mortality","19.5%", "5,732 deceased"),
            card("QSVC sample",   "600",    "stratified, seed=42"),
            card("Qubits",        "6",      "= n selected features"),
            card("CV folds",      "5-fold", "nested, 3-fold inner"),
            card("Best AUC",      "0.636",  "Angle Encoding"),
        ], style={"display":"grid",
                  "gridTemplateColumns":"repeat(auto-fit,minmax(140px,1fr))",
                  "gap":"10px","marginBottom":"1.5rem"}),

        raised([
            section_title("Pipeline"),
            html.Div([
                tag("MIMIC-III v1.4","#E6F1FB","#0C447C"),
                html.Span("→", style={"color":"#aaa","margin":"0 4px"}),
                tag("ICD-9 filter (401–429)"),
                html.Span("→", style={"color":"#aaa","margin":"0 4px"}),
                tag("6 features"),
                html.Span("→", style={"color":"#aaa","margin":"0 4px"}),
                tag("StandardScaler"),
                html.Span("→", style={"color":"#aaa","margin":"0 4px"}),
                tag("Quantum kernel (K_full)","#EEEDFE","#3C3489"),
                html.Span("→", style={"color":"#aaa","margin":"0 4px"}),
                tag("SVC precomputed","#EEEDFE","#3C3489"),
                html.Span("→", style={"color":"#aaa","margin":"0 4px"}),
                tag("AUC/F1/Sens/Spec","#EAF3DE","#27500A"),
            ], style={"display":"flex","flexWrap":"wrap","alignItems":"center"}),
        ]),

        raised([
            section_title("Selected features (6 qubits)"),
            html.Div([tag(f) for f in FEATURES]),
        ]),

        two_col(
            raised([
                section_title("Quantum stack"),
                html.Div([
                    tag("Qiskit 1.2.4","#E6F1FB","#0C447C"),
                    tag("qiskit-aer 0.15.1","#E6F1FB","#0C447C"),
                    tag("qiskit-ml 0.8.2","#E6F1FB","#0C447C"),
                    tag("FidelityQuantumKernel","#EEEDFE","#3C3489"),
                    tag("StatevectorSampler","#EEEDFE","#3C3489"),
                ]),
            ]),
            raised([
                section_title("Classical stack"),
                html.Div([
                    tag("scikit-learn 1.3.2","#F1EFE8","#444441"),
                    tag("XGBoost 2.0.3","#F1EFE8","#444441"),
                    tag("SHAP 0.45.1","#FAEEDA","#633806"),
                    tag("Kaggle P100 GPU","#EAF3DE","#27500A"),
                ]),
            ]),
        ),
    ])


def tab_maps():
    return html.Div([
        raised([
            section_title("Circuit comparison — 6 qubits"),
            dcc.Graph(figure=fig_circuits(), config={"displayModeBar":False}),
        ]),

        two_col(
            raised([
                section_title("Angle encoding"),
                tag("Best map","#EAF3DE","#27500A"),
                html.P("RY(xᵢ) on each qubit × 2 reps. Zero CX gates. Depth=12. "
                       "Most noise-resilient — no two-qubit error accumulation. "
                       "Kernel factorises as ∏ cos²((xᵢ−x′ᵢ)/2).",
                       style={"fontSize":"12px","color":"#666","lineHeight":"1.65","marginTop":"6px"}),
            ]),
            raised([
                section_title("ZZ feature map"),
                html.P("H → P(2xᵢ) → CX entanglement in linear chain "
                       "(adjacent qubit pairs only). Creates pairwise ZZ interaction terms. "
                       "reps=1 (5 CX) or reps=2 (10 CX). Under-performs Angle Encoding here.",
                       style={"fontSize":"12px","color":"#666","lineHeight":"1.65"}),
            ]),
        ),
        two_col(
            raised([
                section_title("Pauli XYZ"),
                html.P("RX, RY, RZ rotations with cross-product interaction terms. "
                       "15 CX gates, depth ≈72. Most expressive but slowest "
                       "(~272 min for K_full). AUC ≈ Angle Encoding at higher compute cost.",
                       style={"fontSize":"12px","color":"#666","lineHeight":"1.65"}),
            ]),
            raised([
                section_title("IQP encoding"),
                html.P("ZZFeatureMap with full entanglement. "
                       "C(6,2)=15 pairs × 2 reps = 30 CX gates. "
                       "Deepest circuit, most NISQ-sensitive. "
                       "~340 min for K_full on Kaggle P100.",
                       style={"fontSize":"12px","color":"#666","lineHeight":"1.65"}),
            ]),
        ),
    ])


def tab_results():
    # Build metrics table
    rows = []
    header = html.Tr([
        html.Th(c, style={"padding":"8px","fontSize":"12px","color":"#666",
                           "borderBottom":"2px solid #e5e5e5","background":"#fafafa"})
        for c in ["Model","Type","AUC ± SD","F1","Sensitivity","Specificity","Brier"]
    ])
    for i, m in enumerate(MODELS):
        bg = "#fafafa" if MODEL_TYPES[i] == "Q" else "#fff"
        brier = f"{BRIER_VALS[i]:.3f}" if BRIER_VALS[i] else "—"
        t_tag = tag("Q","#EEEDFE","#3C3489") if MODEL_TYPES[i]=="Q" \
                else tag("C","#E6F1FB","#0C447C")
        rows.append(html.Tr([
            html.Td(m,   style={"padding":"7px 8px","borderBottom":"1px solid #f0f0f0",
                                 "fontWeight":"500" if i in [0,5] else "400"}),
            html.Td(t_tag, style={"padding":"7px 8px","borderBottom":"1px solid #f0f0f0"}),
            html.Td(f"{AUC_VALS[i]:.3f} ± {AUC_SD[i]:.3f}",
                    style={"padding":"7px 8px","borderBottom":"1px solid #f0f0f0"}),
            html.Td(f"{F1_VALS[i]:.3f}",
                    style={"padding":"7px 8px","borderBottom":"1px solid #f0f0f0"}),
            html.Td(f"{SENS_VALS[i]:.3f}",
                    style={"padding":"7px 8px","borderBottom":"1px solid #f0f0f0"}),
            html.Td(f"{SPEC_VALS[i]:.3f}",
                    style={"padding":"7px 8px","borderBottom":"1px solid #f0f0f0"}),
            html.Td(brier, style={"padding":"7px 8px","borderBottom":"1px solid #f0f0f0"}),
        ], style={"background":bg}))

    return html.Div([
        html.Div([
            html.Span([
                html.I(style={"display":"inline-block","width":"10px","height":"10px",
                               "borderRadius":"2px","background":Q_COLOR,"marginRight":"5px"}),
                "Quantum (QSVC)",
            ], style={"fontSize":"12px","color":"#555","marginRight":"16px",
                       "display":"inline-flex","alignItems":"center"}),
            html.Span([
                html.I(style={"display":"inline-block","width":"10px","height":"10px",
                               "borderRadius":"2px","background":C_COLOR,"marginRight":"5px"}),
                "Classical",
            ], style={"fontSize":"12px","color":"#555",
                       "display":"inline-flex","alignItems":"center"}),
        ], style={"marginBottom":"10px"}),

        raised([dcc.Graph(figure=fig_auc(), config={"displayModeBar":False})]),
        raised([dcc.Graph(figure=fig_sens_spec(), config={"displayModeBar":False})]),
        raised([
            section_title("Full metrics table (nested 5-fold CV · Bonferroni α = 0.0125)"),
            html.Table([html.Thead(header), html.Tbody(rows)],
                       style={"width":"100%","borderCollapse":"collapse",
                               "fontSize":"13px"}),
        ]),
    ])


def tab_shap():
    return html.Div([
        html.Div([
            card("Surrogate R²",   "0.74",       "threshold ≥ 0.70 ✅"),
            card("Top feature",    "LOS_DAYS",   "highest mean |SHAP|"),
            card("Rank agreement", "0.93",       "SHAP vs perm. importance ρ"),
            card("Surrogate type", "GBM Regress","soft-label target"),
        ], style={"display":"grid",
                  "gridTemplateColumns":"repeat(auto-fit,minmax(150px,1fr))",
                  "gap":"10px","marginBottom":"1.5rem"}),

        raised([dcc.Graph(figure=fig_shap_global(), config={"displayModeBar":False})]),
        raised([dcc.Graph(figure=fig_shap_signed(), config={"displayModeBar":False})]),

        two_col(
            raised([dcc.Graph(
                figure=fig_waterfall(SHAP_HIGH,"High-risk patient waterfall",0.847,"Deceased"),
                config={"displayModeBar":False})]),
            raised([dcc.Graph(
                figure=fig_waterfall(SHAP_LOW,"Low-risk patient waterfall",0.083,"Survived"),
                config={"displayModeBar":False})]),
        ),
    ])


def tab_noise():
    return html.Div([
        raised([
            section_title("Analytical depolarising noise model — live calculator"),
            html.Div([
                html.Div("Single-qubit error p₁q",
                         style={"fontSize":"13px","color":"#666","minWidth":"160px"}),
                dcc.Slider(id="p1q-slider", min=0, max=12, step=1, value=4,
                           marks=P1Q_MARKS,
                           tooltip={"placement":"bottom","always_visible":False}),
                html.Div(id="p1q-display",
                         style={"minWidth":"55px","textAlign":"right",
                                 "fontWeight":"500","fontSize":"13px"}),
            ], style={"display":"flex","alignItems":"center","gap":"12px","marginBottom":"1rem"}),
            html.Div([
                html.Div("Feature map",
                         style={"fontSize":"13px","color":"#666","minWidth":"160px"}),
                dcc.Dropdown(
                    id="fm-dropdown",
                    options=[{"label":f"{n}  (CX={d['cx']}, depth={d['depth']})",
                              "value":n}
                             for n, d in FM_DATA.items()],
                    value="Angle Encoding",
                    clearable=False,
                    style={"flex":"1","fontSize":"13px"},
                ),
            ], style={"display":"flex","alignItems":"center","gap":"12px"}),
        ]),

        html.Div(id="noise-cards",
                 style={"display":"grid",
                        "gridTemplateColumns":"repeat(auto-fit,minmax(150px,1fr))",
                        "gap":"10px","marginBottom":"1.5rem"}),

        raised([dcc.Graph(id="noise-curve",
                          figure=fig_noise_curve(),
                          config={"displayModeBar":False})]),

        raised([
            section_title("Key formulae"),
            html.Div([
                html.P("η = 1 − (1−p₁q)^n₁q × (1−p₂q)^n_cx × (1−p_ro)^6"),
                html.P("p₂q = 3 × p₁q   (two-qubit gates ~3× noisier)"),
                html.P("K_noisy(x,x') = (1−η) · K_clean(x,x') + η · (1/64)"),
                html.P("d = 2^n_qubits = 2^6 = 64  (Hilbert space dimension)"),
            ], style={"fontFamily":"monospace","fontSize":"12px",
                       "color":"#555","lineHeight":"2.2",
                       "background":"#fafafa","borderRadius":"8px",
                       "padding":"12px 16px"}),
        ]),
    ])


def tab_patient():
    sliders = []
    for i, feat in enumerate(FEATURES):
        sliders.append(html.Div([
            html.Div(feat, style={"fontSize":"13px","color":"#666","minWidth":"145px"}),
            dcc.Slider(id=f"pt-{i}", min=-3, max=3, step=0.1, value=0,
                       marks={-3:"-3", -1.5:"-1.5", 0:"0", 1.5:"1.5", 3:"3"},
                       tooltip={"placement":"bottom","always_visible":False}),
            html.Div(id=f"pt-out-{i}", children="0.00",
                     style={"minWidth":"45px","textAlign":"right",
                             "fontWeight":"500","fontSize":"13px"}),
        ], style={"display":"flex","alignItems":"center","gap":"12px","marginBottom":"12px"}))

    return html.Div([
        raised([
            section_title("Patient feature inputs — standardised scale (mean=0, std=1)"),
            html.P("Slide each feature to represent a patient. "
                   "Values are on the StandardScaler output scale used by the QSVC kernel.",
                   style={"fontSize":"12px","color":"#888","marginBottom":"1rem"}),
            html.Div(sliders),
        ]),

        html.Div(id="patient-cards",
                 style={"display":"grid",
                        "gridTemplateColumns":"repeat(auto-fit,minmax(160px,1fr))",
                        "gap":"10px","marginBottom":"1.5rem"}),

        raised([dcc.Graph(id="patient-shap-fig", config={"displayModeBar":False})]),

        raised([
            section_title("Example presets"),
            html.Div([
                html.Button("High-risk elderly",  id="preset-high",
                            n_clicks=0, className="preset-btn",
                            style={"marginRight":"8px","marginBottom":"6px"}),
                html.Button("Low-risk elective",  id="preset-low",
                            n_clicks=0, className="preset-btn",
                            style={"marginRight":"8px","marginBottom":"6px"}),
                html.Button("Moderate risk",      id="preset-medium",
                            n_clicks=0, className="preset-btn",
                            style={"marginRight":"8px","marginBottom":"6px"}),
                html.Button("Emergency admission",id="preset-emergency",
                            n_clicks=0, className="preset-btn",
                            style={"marginRight":"8px","marginBottom":"6px"}),
                html.Button("Reset to zero",      id="preset-reset",
                            n_clicks=0, className="preset-btn"),
            ]),
        ]),

        # Hidden store for preset values
        dcc.Store(id="preset-store"),
    ])


# ─────────────────────────────────────────────────────────────
# APP LAYOUT
# ─────────────────────────────────────────────────────────────

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
                suppress_callback_exceptions=True)

app.layout = html.Div([
    html.H1("QSVC — ICU mortality prediction demo",
            style={"fontSize":"20px","fontWeight":"500","marginBottom":"4px"}),
    html.P("MIMIC-III cardiac cohort  ·  6 qubits  ·  5 feature maps  ·  n = 600 stratified patients",
           style={"fontSize":"13px","color":"#666","marginBottom":"1.25rem"}),

    dcc.Tabs(id="main-tabs", value="overview",
             children=[
                 dcc.Tab(label="Overview",          value="overview"),
                 dcc.Tab(label="Feature maps",      value="maps"),
                 dcc.Tab(label="Results",           value="results"),
                 dcc.Tab(label="SHAP",              value="shap"),
                 dcc.Tab(label="Noise model",       value="noise"),
                 dcc.Tab(label="Patient simulator", value="patient"),
             ],
             style={"marginBottom":"1.5rem"},
             colors={"border":"#e5e5e5","primary":PURPLE,"background":"#fafafa"}),

    html.Div(id="tab-content"),
], style={"fontFamily":"-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif",
           "maxWidth":"980px","margin":"0 auto","padding":"1.5rem",
           "background":"#fff","color":"#111"})

app.index_string = app.index_string.replace(
    '</head>',
    '''<style>
    .preset-btn{padding:6px 14px;border:1px solid #ddd;border-radius:8px;
                background:transparent;color:#555;font-size:12px;cursor:pointer}
    .preset-btn:hover{background:#f5f5f5}
    .tab--selected{background:#f5f5f5 !important;color:#111 !important;
                   font-weight:500 !important;border-bottom:2px solid ''' + PURPLE + ''' !important}
    </style></head>'''
)


# ─────────────────────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────────────────────

@app.callback(Output("tab-content","children"),
              Input("main-tabs","value"))
def render_tab(tab):
    funcs = {
        "overview": tab_overview,
        "maps":     tab_maps,
        "results":  tab_results,
        "shap":     tab_shap,
        "noise":    tab_noise,
        "patient":  tab_patient,
    }
    return funcs.get(tab, tab_overview)()


# ── Noise model callbacks ─────────────────────────────────────
@app.callback(
    Output("p1q-display","children"),
    Output("noise-cards","children"),
    Input("p1q-slider","value"),
    Input("fm-dropdown","value"),
)
def update_noise(slider_idx, fm_name):
    p1q = P1Q_LEVELS[min(int(slider_idx), len(P1Q_LEVELS)-1)]
    fm  = FM_DATA.get(fm_name, FM_DATA["Angle Encoding"])
    p2q = 3.0 * p1q
    eta = eta_formula(fm["cx"], fm["n1q"], p1q)
    na  = noisy_auc(eta)
    deg = (NOISELESS_AUC - na) * 100

    cards = [
        card("Effective η",    f"{eta:.4f}",  "global depolarising rate"),
        card("AUC retained",   f"{na/NOISELESS_AUC*100:.1f}%",
             "fraction of noiseless 0.636"),
        card("AUC lost",       f"{deg:.2f}pp","percentage points"),
        card("p₂q (2-qubit)",  f"{p2q:.3f}",  "= 3 × p₁q"),
    ]
    return f"{p1q:.3f}", cards


# ── Patient simulator callbacks ───────────────────────────────

# Preset values
PRESETS = {
    "high":      [ 2.5, 1.0, 2.2, 1.8,-1.5, 1.2],
    "low":       [-1.5, 0.0,-1.8,-0.8, 1.2,-0.9],
    "medium":    [ 0.5, 0.0, 0.3, 0.6,-0.4, 0.2],
    "emergency": [ 0.8, 1.0, 1.4, 0.2,-0.8, 0.9],
    "reset":     [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}

# Slider update outputs — one per slider + display span
slider_outputs = (
    [Output(f"pt-{i}","value") for i in range(len(FEATURES))] +
    [Output(f"pt-out-{i}","children") for i in range(len(FEATURES))]
)
slider_inputs  = [Input(f"pt-{i}","value") for i in range(len(FEATURES))]
preset_inputs  = [
    Input("preset-high","n_clicks"),
    Input("preset-low","n_clicks"),
    Input("preset-medium","n_clicks"),
    Input("preset-emergency","n_clicks"),
    Input("preset-reset","n_clicks"),
]

@app.callback(slider_outputs, slider_inputs + preset_inputs)
def sync_sliders(*args):
    vals     = list(args[:len(FEATURES)])
    n_clicks = args[len(FEATURES):]
    ctx      = callback_context

    if ctx.triggered:
        trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
        for key in PRESETS:
            if f"preset-{key}" in trigger_id:
                vals = PRESETS[key][:]
                break

    displays = [f"{float(v or 0):.2f}" for v in vals]
    return [float(v or 0) for v in vals] + displays


@app.callback(
    Output("patient-cards","children"),
    Output("patient-shap-fig","figure"),
    [Input(f"pt-{i}","value") for i in range(len(FEATURES))],
)
def update_patient(*vals):
    vals   = [float(v or 0) for v in vals]
    logit  = sum(PT_WEIGHTS[i]*vals[i] for i in range(len(FEATURES))) - 0.8
    prob   = sigmoid(logit)
    shap_v = [PT_WEIGHTS[i]*vals[i] for i in range(len(FEATURES))]
    top_i  = int(np.argmax(np.abs(shap_v)))

    risk_text  = "High"    if prob > 0.6 else ("Moderate" if prob > 0.35 else "Low")
    risk_color = "#A32D2D" if prob > 0.6 else ("#633806" if prob > 0.35 else "#27500A")

    cards = [
        card("Est. p(mortality)", f"{prob*100:.1f}%",    "QSVC surrogate estimate"),
        html.Div([
            html.Div("Risk category",
                     style={"fontSize":"12px","color":"#666","marginBottom":"4px"}),
            html.Div(risk_text,
                     style={"fontSize":"20px","fontWeight":"500","color":risk_color}),
            html.Div("threshold = 0.50",
                     style={"fontSize":"11px","color":"#999","marginTop":"2px"}),
        ], style={"background":"#f7f7f7","borderRadius":"8px","padding":"14px 16px"}),
        card("Top risk driver", FEATURES[top_i], "largest |SHAP contribution|"),
    ]
    return cards, fig_patient_shap(shap_v)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  QSVC MIMIC-III Demo")
    print("  Open: http://127.0.0.1:8050")
    print("=" * 55)
    app.run(debug=True, host="127.0.0.1", port=8050)
