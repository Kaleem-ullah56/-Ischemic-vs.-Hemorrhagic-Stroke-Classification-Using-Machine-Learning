from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "stroke_model.joblib"
FIG_DIR = ROOT / "figures"

st.set_page_config(page_title="Stroke Type Classifier", page_icon="🧠", layout="wide")


@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["threshold"]


def hemorrhage_score(model, frame):
    """Probability for models that have it (RF, LR); decision score for SVM."""
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(frame)[0, 1])
    return float(model.decision_function(frame)[0])


def show_figure(name, caption):
    path = FIG_DIR / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure '{name}.png' not found in the figures folder.")


try:
    model, threshold = load_model()
except FileNotFoundError:
    st.error(f"Model file not found at {MODEL_PATH}. Run the notebook first.")
    st.stop()

# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🧠 Stroke Type Classifier")
    st.caption("Ischemic vs. hemorrhagic stroke, from basic clinical data")
    st.markdown(f"**Model:** {type(model.named_steps['model']).__name__}")
    st.markdown("**Data:** International Stroke Trial (about 18,000 patients)")
    st.error("Educational project. **Not for medical use.** Only a brain scan "
             "(CT or MRI) can tell the stroke types apart.")

tab_predict, tab_perf, tab_data, tab_about = st.tabs(
    ["🩺 Predict", "📊 Model performance", "🗂️ Dataset insights", "ℹ️ About"])

# ---------------- predict ----------------
with tab_predict:
    st.subheader("Patient details")
    yn = {"No": "N", "Yes": "Y"}
    deficits = {"No": "N", "Yes": "Y", "Can't assess": "C"}
    consc = {"Fully alert": "F", "Drowsy": "D", "Unconscious": "U"}
    stype = {"Total anterior circulation (TACS)": "TACS", "Partial anterior circulation (PACS)": "PACS",
             "Posterior circulation (POCS)": "POCS", "Lacunar (LACS)": "LACS", "Other": "OTH"}
    deficit_names = ["Face deficit", "Arm/hand deficit", "Leg/foot deficit", "Speech problem (dysphasia)",
                     "Loss of half the visual field", "Visuospatial disorder",
                     "Brainstem/cerebellar signs", "Other deficit"]

    with st.form("patient_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (years)", 16, 100, 65)
        sbp = c2.number_input("Systolic blood pressure (mmHg)", 70, 300, 160)
        delay = c3.number_input("Hours since symptoms started", 1, 48, 12)
        sex = c1.selectbox("Sex", ["M", "F"])
        cons = c2.selectbox("Consciousness", list(consc))
        syn = c3.selectbox("Stroke syndrome", list(stype))
        af = c1.selectbox("Atrial fibrillation", list(yn))
        sleep = c2.selectbox("Symptoms noticed on waking", list(yn))

        st.markdown("**Neurological deficits**")
        cols = st.columns(4)
        defs = [cols[i % 4].selectbox(n, list(deficits), key=f"d{i}") for i, n in enumerate(deficit_names)]
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = {"AGE": age, "RSBP": sbp, "RDELAY": delay, "SEX": sex, "RCONSC": consc[cons],
               "RATRIAL": yn[af], "RSLEEP": yn[sleep], "STYPE": stype[syn]}
        row.update({f"RDEF{i}": deficits[d] for i, d in enumerate(defs, start=1)})
        score = hemorrhage_score(model, pd.DataFrame([row]))
        flagged = score >= threshold

        st.divider()
        a, b, c = st.columns(3)
        a.metric("Model output", "Hemorrhagic" if flagged else "Ischemic")
        b.metric("Hemorrhage score", f"{score:.3f}", f"{score - threshold:+.3f} vs cut-off")
        c.metric("Cut-off", f"{threshold:.3f}")
        if flagged:
            st.warning("The score is above the cut-off, so the model flags possible hemorrhage.")
        else:
            st.success("The score is below the cut-off, so the model leans ischemic.")
        st.caption("The model was tuned to catch most hemorrhages, so many flags are false alarms. "
                   "This is a score, not a real probability.")

# ---------------- performance ----------------
with tab_perf:
    st.subheader("How well does the model work?")
    metrics = ROOT / "models" / "metrics.csv"
    if metrics.exists():
        st.dataframe(pd.read_csv(metrics, index_col=0).round(3), use_container_width=True)
    left, right = st.columns(2)
    with left:
        show_figure("model_comparison", "Model comparison on the test set")
        show_figure("roc_pr", "ROC and precision-recall curves")
        show_figure("score_distributions", "How well each model separates the classes")
        show_figure("cv_vs_test", "Cross-validation vs test ROC-AUC")
    with right:
        show_figure("confusion_matrices", "Confusion matrices")
        show_figure("cumulative_gain", "Cumulative gain")
        show_figure("feature_importance", "Permutation feature importance")
        show_figure("model_drivers", "What drives the predictions")
    st.info("A model that always answers 'ischemic' gets about 97% accuracy, which is why accuracy "
            "alone is misleading here. Recall and ROC-AUC matter more.")

# ---------------- dataset ----------------
with tab_data:
    st.subheader("Exploring the data")
    left, right = st.columns(2)
    with left:
        show_figure("class_balance", "Only about 3% of patients are hemorrhagic")
        show_figure("correlation", "Correlation of numeric features")
    with right:
        show_figure("numeric_features", "Age, blood pressure and delay")
    show_figure("categorical_features", "Hemorrhage rate by category (red line = overall rate)")

# ---------------- about ----------------
with tab_about:
    st.subheader("About this project")
    st.markdown("""
**Goal:** classify stroke as ischemic (blocked vessel) or hemorrhagic (bleeding) with machine learning.

**Data:** International Stroke Trial. Patients were enrolled as suspected ischemic strokes, so the
hemorrhagic cases are not typical of all strokes.

**Models compared:** Logistic Regression, Random Forest and SVM, with class weighting for the imbalance.

**Limitations:**
- Bedside data separates the stroke types only weakly; a CT scan is the real test.
- Data is from 1991 to 1996.
- This is a student project and must not be used for medical decisions.
""")
