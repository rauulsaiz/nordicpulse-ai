"""Compare KPIs: extracted values side by side, with provenance and source pages."""

import pandas as pd
import streamlit as st

from nordicpulse.app.charts import format_value, kpi_bar_chart
from nordicpulse.app.ui import PAGE_SEARCH, extractions, show_pdf_page, theme_mode
from nordicpulse.normalization.normalize import load_kpi_defs

UNIT_LABEL = {"money": "million EUR", "emissions": "tonnes CO₂e", "energy": "MWh",
              "percent": "%", "count": "number", "rate": "as reported"}

st.title("📊 Compare KPIs")
df = extractions()
defs = load_kpi_defs()

if df.empty:
    st.info(
        "**No KPIs extracted yet.** The extraction step asks an LLM (Claude Haiku) for each "
        "KPI of each report and verifies the answer against the source. Run:\n\n"
        "`python -m nordicpulse.extraction.extractor`\n\n"
        "Meanwhile you can find any figure yourself on the **Search** page.")
    st.page_link(PAGE_SEARCH, label="Go to search", icon=":material/search:")
    st.subheader("KPIs that will be compared")
    st.dataframe(pd.DataFrame([{"KPI": k.label, "Category": k.category.title(),
                                "Normalized to": UNIT_LABEL[k.dimension],
                                "What it is": k.description} for k in defs.values()]),
                 hide_index=True, width="stretch")
    st.stop()

models = sorted(df["model"].unique())
c1, c2, c3 = st.columns([2, 3, 1])
model = c1.selectbox("Extracted with", models)
available = [k for k in defs if k in set(df.loc[df["model"] == model, "kpi"])]
kpi = c2.selectbox("KPI", available, format_func=lambda k: defs[k].label)
kd = defs[kpi]
currency = (c3.segmented_control("Currency", ["EUR", "DKK"], default="EUR") or "EUR"
            if kd.dimension == "money" else None)
st.caption(kd.description)

sub = df[(df["model"] == model) & (df["kpi"] == kpi)].copy()
found = sub[sub["found"] & sub["value"].notna()].copy()
unit = found["unit"].dropna().iloc[0] if not found.empty else ""
if kd.dimension == "money" and currency and currency != "EUR" and not found.empty:
    from nordicpulse.normalization.currency import default_rates

    rates = default_rates()
    found["value"] = [rates.convert(v, "EUR", currency, int(y), kd.fx_basis)[0]
                      for v, y in zip(found["value"], found["year"])]
    unit = f"million {currency}"

if found.empty:
    st.warning("This KPI was not found in any report.")
else:
    st.plotly_chart(kpi_bar_chart(found, unit, theme_mode()), width="stretch",
                    config={"displayModeBar": False})
    n_ver = int(found["verified"].sum())
    st.caption(f"{n_ver} of {len(found)} values passed every automatic check (source "
               "passage, verbatim quote, number in quote, unit). Hover a bar for its page.")

st.subheader("Where each number comes from")
table = sub.sort_values(["company", "year"])[
    ["company", "year", "reported_value", "reported_unit", "value", "unit", "page",
     "verified", "confidence", "definition", "quote", "notes"]]
st.dataframe(table, hide_index=True, width="stretch", column_config={
    "company": "Company", "year": st.column_config.NumberColumn("Year", format="%d"),
    "reported_value": st.column_config.NumberColumn("As reported", format="%.2f"),
    "reported_unit": "Unit",
    "value": st.column_config.NumberColumn("Normalized", format="%.2f"),
    "unit": "Normalized unit", "page": st.column_config.NumberColumn("Page", format="%d"),
    "verified": st.column_config.CheckboxColumn("Verified"),
    "confidence": "LLM confidence", "definition": "Line item in the report",
    "quote": "Quote from the report", "notes": "Notes"})

with_page = sub[sub["page"].notna()]
if not with_page.empty:
    options = {f"{r.company} {r.year} · page {int(r.page)}": r for r in with_page.itertuples()}
    choice = st.selectbox("Show the source page", list(options))
    r = options[choice]
    terms = []
    if pd.notna(r.reported_value):
        terms.append(f"{r.reported_value:,.0f}" if float(r.reported_value).is_integer()
                     else format_value(r.reported_value))
    show_pdf_page(f"{r.company_id}_{r.year}", int(r.page), tuple(terms), choice)
