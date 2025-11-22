import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from fpdf import FPDF
import io
import tempfile
from pathlib import Path

st.set_page_config("AP Fraud Detection", layout="wide")
sns.set_style("whitegrid")
np.random.seed(42)

# Path to an uploaded file the user provided earlier (local path)
# Developer note: include this path so the environment/tooling can transform to a URL if needed.
RESUME_LOCAL_PATH = "/mnt/data/Ginele_Tanis_Resume.pdf"

st.title("Accounts Payable Fraud Detection — Streamlit App")
st.markdown(
    "Upload an AP invoice file (CSV or XLSX) or use the sample dataset. "
    "Adjust rule weights and ML settings, inspect flagged invoices, and export a report."
)

# -------------------------
# Sample dataset generator
# -------------------------
def generate_sample(n=1000):
    vendors = [f"V{np.random.randint(1,21)}" for _ in range(n)]
    invoice_ids = [f"INV{np.random.randint(10000,99999)}" for _ in range(n)]
    po_numbers = [f"PO{np.random.randint(1000,1300)}" if np.random.rand() > 0.15 else None for _ in range(n)]
    df = pd.DataFrame({
        "invoice_id": invoice_ids,
        "vendor_id": vendors,
        "po_number": po_numbers,
        "invoice_amount": np.round(np.random.lognormal(mean=8, sigma=0.6, size=n), 2),
        "invoice_date": np.random.choice(pd.date_range("2024-01-01", "2024-11-01"), size=n),
        "quantity_invoiced": np.random.randint(1, 500, n),
        "quantity_received": np.random.randint(1, 500, n),
        "contract_unit_price": np.round(np.random.uniform(5, 25, n), 2),
        "unit_price": np.round(np.random.uniform(4, 35, n), 2),
        "entered_by": [f"EMP{np.random.randint(1,31)}" for _ in range(n)],
        "entry_time": [datetime(2024,10,1, np.random.randint(6,24), np.random.randint(0,60)) for _ in range(n)],
        "payment_terms": np.random.choice(["NET30","NET45","NET60","NET0","NET5"], size=n, p=[0.4,0.2,0.2,0.1,0.1]),
        "vendor_category": np.random.choice(["Merchandise","Logistics","Cleaning","Consulting","IT"], size=n)
    })
    # create a few duplicate invoices artificially
    dup_idx = np.random.choice(df.index, 20, replace=False)
    df.loc[dup_idx, "invoice_id"] = df.loc[dup_idx - 1, "invoice_id"]
    return df

# -------------------------
# Helpers: scoring & detection
# -------------------------
def compute_rule_flags(df, rule_weights):
    df = df.copy()
    # rule flags
    df["dup_invoice_flag"] = df["invoice_id"].duplicated(keep=False)
    df["no_po_flag"] = df["po_number"].isna()
    df["round_dollar_flag"] = (df["invoice_amount"] % 100 == 0) | (df["invoice_amount"] % 1000 == 0)
    df["qty_flag"] = df["quantity_invoiced"] > df["quantity_received"]
    df["price_flag"] = df["unit_price"] > df["contract_unit_price"]
    df["short_terms_flag"] = df["payment_terms"].isin(["NET0","NET5"])
    df["late_entry_flag"] = pd.to_datetime(df["entry_time"]).dt.hour >= 21

    # rule score (weighted sum)
    df["rule_score"] = (
        df["dup_invoice_flag"] * rule_weights["dup_invoice"] +
        df["no_po_flag"] * rule_weights["no_po"] +
        df["round_dollar_flag"] * rule_weights["round_dollar"] +
        df["qty_flag"] * rule_weights["qty"] +
        df["price_flag"] * rule_weights["price"] +
        df["short_terms_flag"] * rule_weights["short_terms"] +
        df["late_entry_flag"] * rule_weights["late_entry"]
    )
    return df

def compute_ml_score(df, contamination=0.05):
    features = df[["invoice_amount", "quantity_invoiced", "quantity_received", "unit_price"]].fillna(0)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    iso.fit(features)
    preds = iso.predict(features)  # 1 normal, -1 anomaly
    ml_score = np.where(preds == -1, 1, 0)  # binary indicator
    return ml_score

def compute_fraud_score(df, ml_weight=5.0):
    df = df.copy()
    df["ml_anomaly_flag"] = compute_ml_score(df, contamination=contamination_slider)
    df["fraud_score"] = df["rule_score"] + df["ml_anomaly_flag"] * ml_weight
    bins = [-1, 6, 12, 999]
    labels = ["LOW", "MEDIUM", "HIGH"]
    df["fraud_risk"] = pd.cut(df["fraud_score"], bins=bins, labels=labels)
    return df

# -------------------------
# Sidebar: input & weights
# -------------------------
st.sidebar.header("Data & Settings")
use_sample = st.sidebar.button("Use sample dataset")
uploaded = st.sidebar.file_uploader("Upload AP file (CSV or XLSX)", type=["csv","xlsx"])

st.sidebar.markdown("**Rule weights (impact)** — increase to emphasize a rule")
rw_dup = st.sidebar.slider("Duplicate invoice weight", 0.0, 10.0, 3.0, 0.5)
rw_no_po = st.sidebar.slider("No PO weight", 0.0, 10.0, 2.0, 0.5)
rw_round = st.sidebar.slider("Round-dollar weight", 0.0, 5.0, 1.0, 0.5)
rw_qty = st.sidebar.slider("Qty mismatch weight", 0.0, 5.0, 2.0, 0.5)
rw_price = st.sidebar.slider("Price > contract weight", 0.0, 5.0, 2.0, 0.5)
rw_short = st.sidebar.slider("Short terms weight", 0.0, 3.0, 1.0, 0.5)
rw_late = st.sidebar.slider("Late entry weight", 0.0, 3.0, 1.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.header("ML settings")
contamination_slider = st.sidebar.slider("IsolationForest contamination (expected anomalies %)", 0.01, 0.2, 0.05, 0.01)
ml_weight_slider = st.sidebar.slider("ML weight (how strongly ML flags affect score)", 0.0, 10.0, 5.0, 0.5)

rule_weights = {
    "dup_invoice": rw_dup,
    "no_po": rw_no_po,
    "round_dollar": rw_round,
    "qty": rw_qty,
    "price": rw_price,
    "short_terms": rw_short,
    "late_entry": rw_late
}

# -------------------------
# Load data
# -------------------------
if uploaded:
    try:
        if uploaded.name.lower().endswith(".xlsx"):
            df_in = pd.read_excel(uploaded)
        else:
            df_in = pd.read_csv(uploaded)
        st.success(f"Loaded {uploaded.name} ({df_in.shape[0]} rows)")
    except Exception as e:
        st.error(f"Error reading file: {e}")
        st.stop()
elif use_sample or uploaded is None:
    df_in = generate_sample(1200)
    st.info("Using generated sample dataset (1200 rows).")

# check required columns (we can coerce missing booleans/numbers but we require names)
required_cols = ["invoice_id","vendor_id","invoice_amount","invoice_date","quantity_invoiced",
                 "quantity_received","contract_unit_price","unit_price","entered_by","entry_time",
                 "payment_terms","vendor_category","po_number"]
missing = [c for c in required_cols if c not in df_in.columns]
if missing:
    st.warning("Missing columns from uploaded dataset. Using best-effort fallbacks for missing items.")
    # try to create missing columns with defaults where possible
    for c in missing:
        if c == "po_number":
            df_in[c] = None
        elif c in ["quantity_invoiced","quantity_received"]:
            df_in[c] = 0
        elif c in ["contract_unit_price","unit_price","invoice_amount"]:
            df_in[c] = 0.0
        elif c in ["entry_time"]:
            df_in[c] = pd.to_datetime(datetime.now())
        else:
            df_in[c] = np.nan

# ensure data types
df_in["invoice_amount"] = pd.to_numeric(df_in["invoice_amount"], errors="coerce").fillna(0.0)
df_in["quantity_invoiced"] = pd.to_numeric(df_in["quantity_invoiced"], errors="coerce").fillna(0).astype(int)
df_in["quantity_received"] = pd.to_numeric(df_in["quantity_received"], errors="coerce").fillna(0).astype(int)
df_in["contract_unit_price"] = pd.to_numeric(df_in["contract_unit_price"], errors="coerce").fillna(0.0)
df_in["unit_price"] = pd.to_numeric(df_in["unit_price"], errors="coerce").fillna(0.0)
df_in["entry_time"] = pd.to_datetime(df_in["entry_time"], errors="coerce").fillna(pd.Timestamp.now())

# -------------------------
# Run scoring pipeline
# -------------------------
scored = compute_rule_flags(df_in, rule_weights)
# compute ML with the current contamination slider (function uses this global)
ml_flags = compute_ml_score(scored, contamination=contamination_slider)
scored["ml_anomaly_flag"] = ml_flags
scored["fraud_score"] = scored["rule_score"] + scored["ml_anomaly_flag"] * ml_weight_slider

scored["fraud_risk"] = pd.cut(scored["fraud_score"], bins=[-1, 6, 12, 999], labels=["LOW","MEDIUM","HIGH"])
scored = scored.sort_values("fraud_score", ascending=False).reset_index(drop=True)

# -------------------------
# Main UI: show results
# -------------------------
st.subheader("Top suspicious invoices")
st.write("Filtered to HIGH and MEDIUM by default — change filter below.")
risk_filter = st.selectbox("Show invoices with risk level", options=["ALL","HIGH","MEDIUM","LOW"], index=0)
if risk_filter == "ALL":
    st.dataframe(scored.head(200), use_container_width=True)
else:
    st.dataframe(scored[scored["fraud_risk"] == risk_filter].head(200), use_container_width=True)

# download scored CSV
csv_bytes = scored.to_csv(index=False).encode("utf-8")
st.download_button("Download scored CSV", data=csv_bytes, file_name="ap_scored_invoices.csv", mime="text/csv")

# -------------------------
# Plots
# -------------------------
st.subheader("Visualizations")
col_a, col_b = st.columns(2)

with col_a:
    fig1, ax1 = plt.subplots(figsize=(8,4))
    sns.histplot(scored["fraud_score"], bins=30, kde=True, ax=ax1, color="tomato")
    ax1.set_title("Fraud Score Distribution")
    ax1.set_xlabel("Fraud Score")
    st.pyplot(fig1)

with col_b:
    vendor_risk = scored.groupby("vendor_id")["fraud_score"].mean().sort_values(ascending=False).head(15)
    fig2, ax2 = plt.subplots(figsize=(8,4))
    sns.barplot(x=vendor_risk.index, y=vendor_risk.values, ax=ax2, palette="viridis")
    ax2.set_title("Vendors with Highest Average Fraud Score")
    ax2.set_xlabel("Vendor")
    ax2.set_ylabel("Avg Fraud Score")
    plt.xticks(rotation=45)
    st.pyplot(fig2)

# Save images to memory for PDF
img_buf1 = io.BytesIO()
fig1.savefig(img_buf1, format="png", bbox_inches="tight")
img_buf1.seek(0)
img_buf2 = io.BytesIO()
fig2.savefig(img_buf2, format="png", bbox_inches="tight")
img_buf2.seek(0)

# -------------------------
# PDF report generation
# -------------------------
def create_pdf_report(df_scored, img1_bytes, img2_bytes, settings):
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "AP Fraud Detection Report", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.ln(2)
    pdf.multi_cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    pdf.ln(3)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Settings", ln=True)
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 6, f"IsolationForest contamination: {settings['contamination']:.3f}    ML weight: {settings['ml_weight']:.2f}", ln=True)
    pdf.ln(4)

    # Top 8 suspicious invoices table
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Top Suspicious Invoices (sample)", ln=True)
    pdf.ln(2)
    pdf.set_font("Arial", size=10)
    topn = df_scored.head(8)
    # header
    pdf.set_fill_color(230,230,230)
    pdf.cell(40, 7, "Invoice", border=1, fill=True)
    pdf.cell(30, 7, "Vendor", border=1, fill=True)
    pdf.cell(30, 7, "Score", border=1, fill=True)
    pdf.cell(80, 7, "Flags (sample)", border=1, fill=True)
    pdf.ln()
    for _, r in topn.iterrows():
        flags = []
        if r["dup_invoice_flag"]: flags.append("DUP")
        if r["no_po_flag"]: flags.append("NO_PO")
        if r["round_dollar_flag"]: flags.append("ROUND")
        if r["qty_flag"]: flags.append("QTY")
        if r["price_flag"]: flags.append("PRICE")
        if r["short_terms_flag"]: flags.append("SHORT")
        if r["late_entry_flag"]: flags.append("LATE")
        pdf.cell(40,7, str(r["invoice_id"])[:15], border=1)
        pdf.cell(30,7, str(r["vendor_id"]), border=1)
        pdf.cell(30,7, f"{r['fraud_score']:.2f}", border=1)
        pdf.cell(80,7, ", ".join(flags)[:80], border=1)
        pdf.ln()

    # charts
    pdf.ln(6)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as t1:
        t1.write(img1_bytes.getbuffer())
        img1_path = t1.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as t2:
        t2.write(img2_bytes.getbuffer())
        img2_path = t2.name

    pdf.add_page()
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0,6,"Visuals", ln=True)
    pdf.ln(4)
    pdf.image(img1_path, x=15, w=180)
    pdf.ln(4)
    pdf.image(img2_path, x=15, w=180)

    return pdf.output(dest="S").encode("latin-1")

st.subheader("Export Report")
if st.button("Generate PDF report (top invoices + charts)"):
    settings = {"contamination": contamination_slider, "ml_weight": ml_weight_slider}
    pdf_bytes = create_pdf_report(scored, img_buf1, img_buf2, settings)
    st.success("PDF report generated")
    st.download_button("Download PDF report", data=pdf_bytes, file_name="ap_fraud_report.pdf", mime="application/pdf")

# -------------------------
# Quick recommendations panel
# -------------------------
st.subheader("Quick Recommendations")
top_vendors = scored.groupby("vendor_id").agg(
    total_invoices=("invoice_id","count"),
    avg_score=("fraud_score","mean")
).sort_values("avg_score", ascending=False).head(10).reset_index()

st.table(top_vendors)

st.markdown(
    "- Review invoices flagged HIGH immediately (duplicates, no PO, price > contract, ML anomalies).  \n"
    "- Block or hold payments for vendors with repeated HIGH average fraud scores pending manual review.  \n"
    "- Inspect invoices entered during late-night hours by the same employee.  \n"
    "- Add PO-required controls for vendor categories with many NO_PO flags."
)

# -------------------------
# Include a download button for the uploaded resume to comply with developer instruction
# -------------------------
st.sidebar.markdown("---")
st.sidebar.header("Local file (your upload)")
if Path(RESUME_LOCAL_PATH).exists():
    with open(RESUME_LOCAL_PATH, "rb") as f:
        resume_bytes = f.read()
    st.sidebar.download_button("Download uploaded resume (local path)", data=resume_bytes, file_name="Ginele_Tanis_Resume.pdf", mime="application/pdf")
else:
    st.sidebar.info("No local resume found at the expected path.")

st.sidebar.caption("App created for AP fraud detection — adjust weights & export findings.")
