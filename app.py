from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Data" / "churn_preprocessed.csv"
MODEL_PATH = ROOT / "model" / "churn_model.joblib"

st.set_page_config(page_title="Churn Intelligence", page_icon="📡", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.7rem; padding-bottom: 2.5rem;}
[data-testid="stMetric"] {background: #11182708; border: 1px solid #80808030; padding: 14px; border-radius: 12px;}
.hero {padding: 1.25rem 1.5rem; border-radius: 16px; background: linear-gradient(120deg,#102a43,#176b87); color: white; margin-bottom: 1rem;}
.hero p {color:#d8eaf2; margin-bottom:0;}
.small-note {color: #718096; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

def risk_band(prob):
    if prob >= 0.65:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"

def advice(prob, row):
    actions = []
    if prob >= 0.65:
        actions.append("Prioritize a personal retention review and proactive outreach.")
    elif prob >= 0.40:
        actions.append("Add to a monitored retention segment and contact selectively.")
    else:
        actions.append("Continue normal service; monitor for changes in usage or support needs.")
    if float(row.get("CustomerCareCalls", 0)) > np.log1p(5):
        actions.append("Review recent customer-care interactions and resolve recurring issues.")
    if float(row.get("CurrentEquipmentDays", 0)) > 300:
        actions.append("Consider a handset upgrade or device-support offer.")
    if float(row.get("MonthsInService", 0)) in range(11, 16):
        actions.append("Review contract or tenure-related concerns and clarify renewal options.")
    if float(row.get("zero_minutes", 0)) == 1:
        actions.append("Check whether low usage reflects service dissatisfaction or an inactive line.")
    return actions

def predict_frame(frame, bundle):
    expected = bundle["feature_names"]
    missing = [c for c in expected if c not in frame.columns]
    if missing:
        raise ValueError("Missing model features: " + ", ".join(missing))
    X = frame[expected].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError("Missing or non-numeric values in: " + ", ".join(bad))
    scaled = bundle["scaler"].transform(X)
    probabilities = bundle["model"].predict_proba(scaled)[:, 1]
    threshold = float(bundle["threshold"])
    result = frame.copy()
    result["Churn_Probability"] = probabilities
    result["Risk_Level"] = [risk_band(p) for p in probabilities]
    result["Predicted_Churn"] = (probabilities >= threshold).astype(int)
    result["Prediction"] = np.where(result["Predicted_Churn"] == 1, "Likely to Churn", "Likely to Stay")
    return result

def show_metric_row(df):
    total = len(df)
    rate = df["Churn"].mean() if "Churn" in df.columns else np.nan
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Customers", f"{total:,}")
    c2.metric("Observed churn rate", f"{rate:.1%}" if pd.notna(rate) else "Not supplied")
    if "Churn_Probability" in df:
        high = int((df["Risk_Level"] == "High").sum())
        c3.metric("High-risk customers", f"{high:,}")
        c4.metric("Average predicted risk", f"{df['Churn_Probability'].mean():.1%}")
    else:
        c3.metric("Input features", "50")
        c4.metric("Model threshold", f"{bundle['threshold']:.1%}")

st.markdown("""
<div class="hero">
  <h1 style="margin:0;">📡 Customer Churn Intelligence</h1>
  <p>Predict customer churn, understand risk segments, and prioritize retention activity.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("The trained model has not been created yet.")
    st.markdown("Open a terminal in the project folder, install requirements, then run:")
    st.code("python -m pip install -r requirements.txt\npython train_model.py\nstreamlit run app.py", language="bash")
    st.stop()

bundle = load_bundle()
try:
    data = load_data()
except Exception as e:
    st.error(f"Could not load the project's processed customer data: {e}")
    st.stop()

if "Churn" not in data.columns:
    st.error("Data/churn_preprocessed.csv must contain the Churn target column.")
    st.stop()

tab_dashboard, tab_single, tab_batch, tab_about = st.tabs(
    ["📊 Executive Dashboard", "🔎 Customer Prediction", "📁 Batch Predictions", "ℹ️ Model & Guide"]
)

with tab_dashboard:
    st.subheader("Portfolio overview")
    show_metric_row(data)
    st.caption("Dashboard statistics describe the supplied historical, preprocessed Cell2Cell dataset.")
    col1, col2 = st.columns(2)
    with col1:
        churn_counts = data["Churn"].map({0:"Stayed",1:"Churned"}).value_counts().rename_axis("Customer outcome").reset_index(name="Customers")
        fig = px.pie(churn_counts, names="Customer outcome", values="Customers", hole=.55,
                     title="Historical customer outcomes")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        tenure = data.assign(Tenure_Group=pd.cut(
            data["MonthsInService"], bins=[-1,10,12,15,20,30,np.inf],
            labels=["0–10","11–12","13–15","16–20","21–30","31+"]
        )).groupby("Tenure_Group", observed=False)["Churn"].mean().mul(100).reset_index()
        fig = px.bar(tenure, x="Tenure_Group", y="Churn", title="Historical churn rate by tenure",
                     labels={"Tenure_Group":"Months in service","Churn":"Churn rate (%)"})
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Customer risk distribution")
    sample = data.drop(columns=["Churn"])
    scored = predict_frame(sample, bundle)
    risk_counts = scored["Risk_Level"].value_counts().reindex(["High","Medium","Low"], fill_value=0).rename_axis("Risk level").reset_index(name="Customers")
    fig = px.bar(risk_counts, x="Risk level", y="Customers", color="Risk level",
                 category_orders={"Risk level":["High","Medium","Low"]},
                 title="Model-scored risk segments")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Highest-risk customer records")
    top = scored.nlargest(10, "Churn_Probability")[["Churn_Probability","Risk_Level","Prediction","MonthsInService","MonthlyRevenue","MonthlyMinutes"]].copy()
    top.insert(0, "Customer record", [f"Record {i+1}" for i in top.index])
    top["Churn_Probability"] = top["Churn_Probability"].map(lambda x: f"{x:.1%}")
    st.dataframe(top.reset_index(drop=True), use_container_width=True, hide_index=True)

with tab_single:
    st.subheader("Score an individual customer")
    st.write("Choose a record from the included preprocessed dataset. You can edit its model-ready feature values before scoring.")
    chosen = st.selectbox("Customer record", options=list(range(len(data))), format_func=lambda x: f"Customer record #{x+1}")
    original = data.drop(columns=["Churn"]).iloc[[chosen]].copy()
    with st.expander("Edit customer features (advanced)", expanded=False):
        st.caption("Values are the engineered/model-ready values used by your notebook. For log-transformed columns, keep the transformed scale.")
        edited = original.copy()
        cols = st.columns(3)
        for i, feature in enumerate(bundle["feature_names"]):
            with cols[i % 3]:
                value = float(original.iloc[0][feature])
                edited.loc[edited.index[0], feature] = st.number_input(
                    feature, value=value, key=f"single_{feature}", format="%.5f"
                )
    if st.button("Predict churn risk", type="primary", use_container_width=False):
        try:
            scored_one = predict_frame(edited, bundle)
            prob = float(scored_one.iloc[0]["Churn_Probability"])
            risk = risk_band(prob)
            a,b,c = st.columns(3)
            a.metric("Churn probability", f"{prob:.1%}")
            b.metric("Risk level", risk)
            c.metric("Prediction", "Likely to Churn" if prob >= bundle["threshold"] else "Likely to Stay")
            st.progress(min(max(prob,0.0),1.0), text="Estimated churn probability")
            st.subheader("Suggested retention actions")
            for action in advice(prob, edited.iloc[0]):
                st.write("• " + action)
            st.caption(f"Decision threshold: {bundle['threshold']:.4f}. This is a decision-support estimate, not a guarantee.")
        except Exception as e:
            st.error(str(e))

with tab_batch:
    st.subheader("Score a customer portfolio")
    st.write("Upload a CSV containing the same 50 preprocessed feature columns used by the training notebook.")
    st.info("The included Data/churn_preprocessed.csv is already in the required format. Do not upload the raw 58-column source file here.")
    uploaded = st.file_uploader("Upload preprocessed customer CSV", type=["csv"])
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded)
            scored = predict_frame(incoming, bundle)
            c1,c2,c3 = st.columns(3)
            c1.metric("Rows scored", f"{len(scored):,}")
            c2.metric("High risk", f"{(scored['Risk_Level']=='High').sum():,}")
            c3.metric("Predicted churn", f"{scored['Predicted_Churn'].sum():,}")
            st.dataframe(scored[["Churn_Probability","Risk_Level","Prediction"]].join(
                incoming.reset_index(drop=True)
            ).head(100), use_container_width=True)
            csv = scored.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download all predictions (CSV)", csv,
                               file_name="customer_churn_predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Could not score this file: {e}")
    else:
        st.caption("Tip: use the download button below to get a sample input template.")
        template = data.drop(columns=["Churn"]).head(5).to_csv(index=False).encode("utf-8")
        st.download_button("Download 5-row input template", template,
                           file_name="churn_input_template.csv", mime="text/csv")

with tab_about:
    st.subheader("Model information")
    st.write("The deployment training script follows the selected approach documented in `notebooks/Churn_Modeling.ipynb`.")
    st.markdown(f"""
    - **Algorithm:** {bundle['metrics'].get('model_name','HistGradientBoosting')}
    - **Decision threshold:** {bundle['threshold']:.4f}
    - **Input features:** {len(bundle['feature_names'])}
    - **Test F1:** {bundle['metrics'].get('test_f1', float('nan')):.3f}
    - **Test precision:** {bundle['metrics'].get('test_precision', float('nan')):.3f}
    - **Test recall:** {bundle['metrics'].get('test_recall', float('nan')):.3f}
    - **Test ROC-AUC:** {bundle['metrics'].get('test_roc_auc', float('nan')):.3f}
    """)
    st.warning("Model limitation: the notebook reports moderate precision and recall trade-offs. Use scores to prioritize human review, not to automatically deny service or make consequential decisions.")
    st.markdown("### Run locally")
    st.code("python -m venv .venv\n# Windows: .venv\\\\Scripts\\\\activate\n# macOS/Linux: source .venv/bin/activate\npython -m pip install -r requirements.txt\npython train_model.py\nstreamlit run app.py", language="bash")
    st.markdown("### Deploy online")
    st.write("Push this project to a GitHub repository, then create a new app in Streamlit Community Cloud. Set the main file path to `app.py`. Run `python train_model.py` locally first and include the generated `model/churn_model.joblib` if your deployment workflow supports committing the model artifact; otherwise configure model training as a build step.")
