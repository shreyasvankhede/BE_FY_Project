"""MPLADS dashboard.   Run:  streamlit run app.py
Reads the files produced by `python run_all.py`."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
ML = ROOT / "ML_Dev"

st.set_page_config(page_title="MPLADS Analysis", page_icon="📊", layout="wide")


@st.cache_data
def load(name):
    p = ML / name
    return pd.read_csv(p) if p.exists() else None


works = load("master_works_v2.csv")
mps = load("mp_summary.csv")
vendors = load("vendor_summary.csv")
flagged = load("flagged_works.csv")

if any(x is None for x in (works, mps, vendors, flagged)):
    st.error("Data files not found. Run `python run_all.py` first.")
    st.stop()

cr = lambda v: f"₹{v / 1e7:,.1f} Cr"

st.sidebar.title("MPLADS Analysis")
page = st.sidebar.radio("View", ["Overview", "Flagged works (ML)", "MP fund utilisation", "Vendors", "Browse all works"])
states = sorted(works.state.dropna().unique())
state = st.sidebar.selectbox("State filter", ["All"] + states)


def by_state(df):
    return df if state == "All" else df[df.state == state]


if page == "Overview":
    st.title("MPLADS works – overview")
    w = by_state(works)
    c = st.columns(4)
    c[0].metric("Works", f"{len(w):,}")
    c[1].metric("Sanctioned", cr(w.sanction_amount.sum()))
    c[2].metric("Paid (expenditure file)", cr(w.total_paid.sum()))
    c[3].metric("Flagged as anomalous", f"{len(by_state(flagged)):,}")
    l, r = st.columns(2)
    l.subheader("Sanctioned amount by state (₹ Cr)")
    l.bar_chart((works.groupby("state").sanction_amount.sum() / 1e7).sort_values(ascending=False).head(15))
    r.subheader("Top work types by count")
    r.bar_chart(w.work_type.value_counts().head(15))
    st.subheader("Days from recommendation to sanction")
    d = w.days_rec_to_sanction.dropna()
    d = d[(d >= 0) & (d <= d.quantile(0.99))]
    st.bar_chart(pd.cut(d, 30).value_counts().sort_index().rename(lambda i: f"{int(i.left)}").to_frame("works"))

elif page == "Flagged works (ML)":
    st.title("Anomalous sanction amounts")
    st.caption("Robust z-score within work type + Isolation Forest. A flag is a lead for review, not proof of wrongdoing "
               "(recall on 5× injected inflation is only ~20%).")
    f = by_state(flagged)
    method = st.multiselect("Flagged by", ["both", "z_only", "if_only"], default=["both"])
    f = f[f.flagged_by.isin(method)]
    c = st.columns(3)
    c[0].metric("Shown", f"{len(f):,}")
    c[1].metric("Total amount", cr(f.sanction_amount.sum()))
    c[2].metric("Round-figure share", f"{f.round_amount.mean():.0%}" if len(f) else "–")
    st.dataframe(
        f.sort_values("sanction_amount", ascending=False)[
            ["work_id", "state", "mp", "constituency", "work_type", "work_description",
             "sanction_amount", "days_rec_to_sanction", "z", "flagged_by"]],
        use_container_width=True, hide_index=True, height=520)
    st.download_button("Download CSV", f.to_csv(index=False), "flagged_works_filtered.csv")

elif page == "MP fund utilisation":
    st.title("MP fund utilisation")
    m = by_state(mps)
    metric = st.radio("Rank by", ["sanction_utilisation", "paid_utilisation"], horizontal=True)
    l, r = st.columns(2)
    l.subheader("Highest")
    l.bar_chart(m.nlargest(15, metric).set_index("mp")[metric])
    r.subheader("Lowest")
    r.bar_chart(m.nsmallest(15, metric).set_index("mp")[metric])
    st.dataframe(m.sort_values(metric, ascending=False), use_container_width=True, hide_index=True, height=420)

elif page == "Vendors":
    st.title("Vendors")
    v = vendors
    top = st.slider("Top N by total paid", 5, 50, 15)
    st.bar_chart(v.nlargest(top, "total_paid").set_index("vendor").total_paid / 1e7)
    st.subheader("Vendors working across many MPs")
    st.dataframe(v.sort_values("n_mps", ascending=False).head(50), use_container_width=True, hide_index=True)
    st.subheader("Vendors with duplicate payment rows")
    st.dataframe(v[v.n_dup_payment_rows > 0].sort_values("n_dup_payment_rows", ascending=False).head(50),
                 use_container_width=True, hide_index=True)

else:
    st.title("Browse all works")
    w = by_state(works)
    q = st.text_input("Search description / MP / constituency")
    if q:
        m = w[["work_description", "mp", "constituency"]].astype(str).apply(lambda s: s.str.contains(q, case=False)).any(axis=1)
        w = w[m]
    st.caption(f"{len(w):,} works")
    st.dataframe(w[["work_id", "state", "mp", "constituency", "work_type", "work_description",
                    "sanction_amount", "work_status", "sanction_date", "completion_date", "total_paid"]].head(2000),
                 use_container_width=True, hide_index=True, height=560)
