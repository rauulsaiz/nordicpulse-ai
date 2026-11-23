"""Plotly figures for the Streamlit app.

Conventions (from the project's data-viz rules): one fixed colour per company, thin
bars with rounded ends and small gaps, a single y-axis, recessive grid, hover tooltips,
values labelled directly on the bars (some series colours are light), text in neutral
ink rather than series colours.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from nordicpulse.app.data import COMPANY_COLORS, COMPANY_ORDER

INK = {"light": {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
                 "grid": "#e1e0d9", "axis": "#c3c2b7"},
       "dark": {"primary": "#f0efec", "secondary": "#c3c2b7", "muted": "#898781",
                "grid": "#2c2c2a", "axis": "#383835"}}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _base_layout(mode: str, height: int) -> dict:
    ink = INK[mode]
    return dict(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=ink["secondary"], size=13),
        hoverlabel=dict(font=dict(family=FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    title=None, font=dict(color=ink["primary"])),
        barcornerradius=4,
    )


def format_value(v: float, unit: str | None = None) -> str:
    """Compact number for labels: 18,822 / 1.8M / 45.5."""
    a = abs(v)
    if a >= 1e6:
        s = f"{v / 1e6:,.2f}M"
    elif a >= 1e4:
        s = f"{v:,.0f}"
    elif a >= 100:
        s = f"{v:,.0f}"
    else:
        s = f"{v:,.1f}"
    return s


def kpi_bar_chart(df: pd.DataFrame, unit: str, mode: str = "light",
                  height: int = 360) -> go.Figure:
    """Grouped bars: x = year, one bar per company (fixed colour), value labels.

    ``df`` columns: company_id, company, year, value, page, verified.
    """
    colors = COMPANY_COLORS[mode]
    ink = INK[mode]
    fig = go.Figure()
    years = sorted(df["year"].unique())
    for cid in [c for c in COMPANY_ORDER if c in set(df["company_id"])]:
        sub = df[df["company_id"] == cid].set_index("year").reindex(years)
        name = df.loc[df["company_id"] == cid, "company"].iloc[0]
        fig.add_bar(
            x=[str(y) for y in years], y=sub["value"], name=name,
            marker=dict(color=colors[cid], line=dict(width=0)),
            text=[format_value(v) if pd.notna(v) else "" for v in sub["value"]],
            textposition="outside", textfont=dict(color=ink["primary"], size=12),
            cliponaxis=False,
            customdata=list(zip(sub["page"].fillna(0).astype(int),
                                sub["verified"].map({True: "verified", False: "check"})
                                .fillna("-"))),
            hovertemplate=(f"<b>{name}</b> %{{x}}<br>%{{y:,.2f}} {unit}"
                           "<br>source: page %{customdata[0]} (%{customdata[1]})"
                           "<extra></extra>"),
        )
    fig.update_layout(**_base_layout(mode, height), barmode="group", bargap=0.35,
                      bargroupgap=0.08)
    fig.update_xaxes(showgrid=False, linecolor=ink["axis"], tickfont=dict(color=ink["primary"]),
                     type="category")
    fig.update_yaxes(gridcolor=ink["grid"], zeroline=True, zerolinecolor=ink["axis"],
                     title=dict(text=unit, font=dict(color=ink["muted"], size=12)),
                     tickfont=dict(color=ink["muted"]), rangemode="tozero")
    return fig


def chunks_per_report_chart(per_report: pd.DataFrame, mode: str = "light",
                            height: int = 300) -> go.Figure:
    """Horizontal stacked bars: chunks per report by type (text, table, table row)."""
    ink = INK[mode]
    df = per_report.copy()
    if "row_chunks" not in df:
        df["row_chunks"] = 0
    df["label"] = df["company"] + " " + df["year"].astype(str)
    df["text_chunks"] = df["chunks"] - df["table_chunks"] - df["row_chunks"]
    df = df.iloc[::-1]  # first report on top
    # One hue (blue), three ordered steps: identity here is "kind of passage", not company.
    steps = (("#184f95", "#2a78d6", "#86b6ef") if mode == "light"
             else ("#9ec5f4", "#3987e5", "#1c5cab"))
    fig = go.Figure()
    for col, name, color in (("text_chunks", "Text passages", steps[0]),
                             ("table_chunks", "Whole tables", steps[1]),
                             ("row_chunks", "Single table rows", steps[2])):
        fig.add_bar(y=df["label"], x=df[col], name=name, orientation="h",
                    marker=dict(color=color, line=dict(width=2, color="rgba(0,0,0,0)")),
                    hovertemplate="%{y}<br>" + name + ": %{x:,}<extra></extra>")
    fig.update_layout(**_base_layout(mode, height), barmode="stack", bargap=0.35)
    fig.update_xaxes(gridcolor=ink["grid"], tickfont=dict(color=ink["muted"]))
    fig.update_yaxes(showgrid=False, tickfont=dict(color=ink["primary"]))
    return fig
