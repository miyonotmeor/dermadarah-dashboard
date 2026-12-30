"""DermaDarah Dashboard: CSC649 group project (blood donation among Malaysians)

Tab 1  Data Visualisation:        the 16 EDA graphs, interactive (filters, sections, layout).
Tab 2  Classification & Prediction: all input questions, one Classify button, the prediction result.

Run:  streamlit run app.py      (run  python train_model.py  once first if donor_model.joblib is missing)
"""
import json
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from charts import CHART_FUNCS, NEEDS_DONORS
import smote_utils  # noqa: F401  (needed so joblib can load the SMOTE model)

st.set_page_config(page_title="DermaDarah Dashboard", page_icon="🩸", layout="wide")

TEAM = ["Muhammad Amirrul Mukminin bin Reduaan (Leader)", "Nurina Syazwina binti Ahmad Kasiran",
        "Nur Aleeya Sofia binti Mohd Tarmizi", "Nur Ayuni Athirah binti Dahari"]
DATA = "blood_survey_2026-11-18_analysis.csv"


# ------------------------------------------------------------------ loading (cached, Module 6/7)
@st.cache_data
def load_data():
    return pd.read_csv(DATA)


@st.cache_data
def load_text():
    with open("eda_text.json", encoding="utf-8") as f:
        return {c["code"]: c for c in json.load(f)}


def rebuild_model(info):
    """Rebuild the exact final model from model_info.json (same split, same SMOTE, same tuned settings).
    Used when donor_model.joblib was saved with a different scikit-learn version than the server has."""
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.naive_bayes import GaussianNB
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    models = {"Decision Tree": DecisionTreeClassifier(random_state=42), "Random Forest": RandomForestClassifier(random_state=42),
              "Logistic Regression": LogisticRegression(max_iter=2000), "KNN": KNeighborsClassifier(),
              "SVM": SVC(probability=True, random_state=42), "Naive Bayes": GaussianNB(), "LDA": LinearDiscriminantAnalysis()}
    est = models[info["best_model"]].set_params(**info["best_params"])
    num, cat = info["numeric"], info["categorical"]
    data = pd.read_csv(DATA)
    X_tr, _, y_tr, _ = train_test_split(data[num + cat], data["ever_donated"], test_size=0.2,
                                        stratify=data["ever_donated"], random_state=42)
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return Pipeline([("prep", prep), ("clf", smote_utils.SMOTEClassifier(est, k=5, random_state=42))]).fit(X_tr, y_tr)


@st.cache_resource
def load_model():
    with open("model_info.json", encoding="utf-8") as f:
        info = json.load(f)
    try:
        model = joblib.load("donor_model.joblib")
    except Exception:
        model = rebuild_model(info)
    return model, info


df = load_data()
TEXT = load_text()
model, INFO = load_model()

st.markdown("""
<style>
.result-yes {background:#FCE8EB;border-left:8px solid #B0122A;padding:18px 22px;border-radius:10px;}
.result-no  {background:#EEF0F3;border-left:8px solid #5A5A60;padding:18px 22px;border-radius:10px;}
.result-big {font-size:1.7rem;font-weight:700;margin:0;}
.bm {color:#6b6b70;font-size:0.9rem;}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ header
st.title("🩸 DermaDarah Dashboard")
st.markdown("**Blood donation among Malaysians: survey insights and a donor classifier**  \n"
            "<span class='bm'>Papan pemuka DermaDarah: hasil kaji selidik dan model klasifikasi penderma</span>",
            unsafe_allow_html=True)
with st.expander("👥 Group members · CSC649 Data Science · UiTM Kampus Jasin"):
    for name in TEAM:
        st.write("•", name)
    st.caption(f"Data: dermadarah.jomana.my survey · {len(df)} respondents (101 real answers + 650 synthetic rows, "
               "as explained in our EDA report)")

# ------------------------------------------------------------------ sidebar filters (for Tab 1)
st.sidebar.header("🔎 Filters (Tab 1)")
st.sidebar.caption("Every chart redraws for the respondents you choose here. Leave a box empty to include everyone.")
f_gender = st.sidebar.multiselect("Gender", sorted(df.gender.unique()), default=[], placeholder="All genders")
f_cat = st.sidebar.multiselect("Respondent group", ["Student", "Civilian", "Police or Army"], default=[],
                               placeholder="All groups")
f_state = st.sidebar.multiselect("State", sorted(df.state.unique()), default=[], placeholder="All states")
a_min, a_max = int(df.age.min()), int(df.age.max())
f_age = st.sidebar.slider("Age range", a_min, a_max, (a_min, a_max))
f_don = st.sidebar.radio("Donation experience", ["Everyone", "Donated before (Yes)", "Never donated (No)"])
if st.sidebar.button("↺ Reset filters"):
    for k in list(st.session_state.keys()):
        if k != "history":
            del st.session_state[k]
    st.rerun()

# an empty box means "everyone"
view = df[df.age.between(*f_age)]
if f_gender:
    view = view[view.gender.isin(f_gender)]
if f_cat:
    view = view[view.category.isin(f_cat)]
if f_state:
    view = view[view.state.isin(f_state)]
if f_don != "Everyone":
    view = view[view.ever_donated == ("Yes" if "Yes" in f_don else "No")]
filtered = len(view) < len(df)
st.sidebar.markdown(f"**Showing {len(view)} of {len(df)} respondents**")

tab1, tab2 = st.tabs(["📊 Data Visualisation", "🤖 Classification & Prediction"])

# ================================================================== TAB 1
with tab1:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Respondents", len(view))
    k2.metric("Donated before", f"{(view.ever_donated == 'Yes').mean() * 100:.0f}%" if len(view) else "–")
    k3.metric("Median age", f"{view.age.median():.0f}" if len(view) else "–")
    k4.metric("Median willingness (1–10)", f"{view.willingness.median():g}" if len(view) else "–")
    k5.metric("Most common blood type", view.blood_type.mode()[0] if len(view) else "–")

    if len(view) < 5:
        st.warning("Too few respondents match these filters (fewer than 5). Please widen the filters in the sidebar.")
    else:
        c1, c2 = st.columns([2, 1])
        layout = c1.radio("Layout", ["Grid (2 charts per row)", "One chart at a time"], horizontal=True)
        show_text = c2.toggle("Show research question & finding", value=True)
        if filtered:
            st.info("Filters are on. The written findings describe the full data set (n = 751); the charts and numbers "
                    "under each chart show your filtered respondents.")

        SECTIONS = {
            "Numerical data (8)": ["N-U1", "N-U2", "N-B1", "N-B2", "N-B3", "N-B4", "N-M1", "N-M2"],
            "Categorical data (8)": ["C-U1", "C-U2", "C-B1", "C-B2", "C-B3", "C-B4", "C-M1", "C-M2"],
        }
        LEVEL = {"U": "Univariate", "B": "Bivariate", "M": "Multivariate"}

        def draw(code):
            t = TEXT[code]
            with st.container(border=True):
                st.markdown(f"**{t['n']}. {code} · {t['title']}**  \n"
                            f"<span class='bm'>{t['type']} · {LEVEL[code[2]]} · columns: {t['columns']}</span>",
                            unsafe_allow_html=True)
                donors = (view.ever_donated == "Yes").sum()
                if code in NEEDS_DONORS and donors < 5:
                    st.info("This chart uses answers that only donors give, and the current filters leave fewer "
                            "than 5 donors. Choose 'Everyone' or 'Donated before' to see it.")
                    return
                try:
                    fig, caption = CHART_FUNCS[code](view)
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)
                    st.caption(caption)
                except Exception as e:  # never break the whole dashboard because of one chart
                    st.warning(f"This chart can't be drawn for the current filters ({type(e).__name__}).")
                    return
                if show_text:
                    with st.expander("Research question & finding"):
                        st.markdown(f"**Research question:** {t['question']}")
                        st.markdown(f"**Why this chart:** {t['why']}")
                        st.markdown(f"**Finding (full data, n = 751):** {t['interpretation']}")

        sub = st.tabs(list(SECTIONS))
        for stab, (sec, codes) in zip(sub, SECTIONS.items()):
            with stab:
                levels = st.multiselect("Show analysis level", list(LEVEL.values()), default=list(LEVEL.values()),
                                        key=f"lvl_{sec}")
                codes = [c for c in codes if LEVEL[c[2]] in levels]
                if not codes:
                    st.info("Pick at least one analysis level.")
                elif layout.startswith("One"):
                    pick = st.selectbox("Choose a chart", codes, key=f"pick_{sec}",
                                        format_func=lambda c: f"{TEXT[c]['n']}. {c} · {TEXT[c]['title']}")
                    draw(pick)
                else:
                    for i in range(0, len(codes), 2):
                        cols = st.columns(2)
                        for col, code in zip(cols, codes[i:i + 2]):
                            with col:
                                draw(code)

        with st.expander("📄 View / download the filtered data"):
            st.dataframe(view, width="stretch", hide_index=True)
            st.download_button("⬇️ Download filtered data (CSV)", view.to_csv(index=False).encode("utf-8"),
                               "dermadarah_filtered.csv", "text/csv")

# ================================================================== TAB 2
with tab2:
    st.subheader("Will this person be a blood donor?")
    st.markdown("Fill in the answers and press **Classify**. The trained model predicts whether the person "
                "**has donated blood before** (Yes / No).  \n<span class='bm'>Isi jawapan dan tekan Classify untuk "
                "mendapatkan ramalan.</span>", unsafe_allow_html=True)

    opts, rng = INFO["options"], INFO["ranges"]
    with st.form("classify_form"):
        st.markdown("**About the person**")
        a, b, c = st.columns(3)
        age = a.number_input("1. Age (years)", min_value=17, max_value=80, value=int(rng["age"][2]), step=1)
        gender = b.selectbox("2. Gender", opts["gender"])
        category = c.selectbox("3. Respondent group", opts["category"])
        a, b, c = st.columns(3)
        state = a.selectbox("4. State", opts["state"])
        weight = b.number_input("5. Weight (kg)", min_value=30.0, max_value=200.0, value=float(rng["weight_kg"][2]), step=0.5)
        blood = c.selectbox("6. Blood type", opts["blood_type"])
        st.markdown("**Health and attitude**")
        a, b = st.columns(2)
        sleep = a.slider("7. Usual sleep per night (hours)", 0.0, 12.0, float(rng["sleep_hours"][2]), 0.5)
        meds = b.slider("8. Days per month taking medicine", 0, 31, int(rng["meds_days_per_month"][2]))
        a, b = st.columns(2)
        tattoo = a.radio("9. Tattoo or piercing in the last 12 months?", opts["tattoo_12m"], horizontal=True)
        will = b.slider("10. Willingness to donate in the next 6 months (1 = not at all, 10 = very)", 1, 10,
                        int(rng["willingness"][2]))
        submitted = st.form_submit_button("🔍 Classify", type="primary", width="stretch")

    if submitted:
        row = pd.DataFrame([{"age": age, "weight_kg": weight, "sleep_hours": sleep, "meds_days_per_month": meds,
                             "willingness": will, "gender": gender, "state": state, "category": category,
                             "blood_type": blood, "tattoo_12m": tattoo}])
        row = row[INFO["numeric"] + INFO["categorical"]]          # same columns, same order as training
        pred = model.predict(row)[0]
        proba = dict(zip(model.classes_, model.predict_proba(row)[0]))
        conf = proba[pred] * 100

        if pred == "Yes":
            st.markdown(f"<div class='result-yes'><p class='result-big'>🩸 Prediction: DONOR (Yes)</p>"
                        f"This person is predicted to <b>have donated blood before</b>.<br>"
                        f"<span class='bm'>Ramalan: pernah menderma darah.</span></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='result-no'><p class='result-big'>⚪ Prediction: NON-DONOR (No)</p>"
                        f"This person is predicted to <b>never have donated blood</b>, a good person to encourage.<br>"
                        f"<span class='bm'>Ramalan: belum pernah menderma darah.</span></div>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Model confidence", f"{conf:.0f}%")
        m2.metric("Chance of 'Yes' (donor)", f"{proba['Yes'] * 100:.0f}%")
        m3.metric("Chance of 'No' (non-donor)", f"{proba['No'] * 100:.0f}%")
        st.progress(float(proba["Yes"]), text=f"Donor probability: {proba['Yes'] * 100:.0f}%")
        notes = []
        if weight < 45: notes.append("Weight is under 45 kg, the minimum for donating in Malaysia.")
        if age < 18: notes.append("Under 18: donors aged 17 need parental consent.")
        if tattoo == "Yes": notes.append("A tattoo or piercing in the last 12 months means waiting before donating.")
        if sleep < 5: notes.append("Less than 5 hours of sleep: donors should sleep well the night before.")
        if notes:
            st.warning("**Eligibility reminders** (from the donation rules, not from the model):  \n" + "  \n".join("• " + n for n in notes))

        st.session_state.setdefault("history", []).append(
            {"time": datetime.now().strftime("%H:%M:%S"), **row.iloc[0].to_dict(), "prediction": pred,
             "confidence_%": round(conf, 1)})

    if st.session_state.get("history"):
        st.markdown("#### 🗂️ Prediction history (this session)")
        hist = pd.DataFrame(st.session_state["history"])
        st.dataframe(hist, width="stretch", hide_index=True)
        h1, h2 = st.columns(2)
        h1.download_button("⬇️ Download history (CSV)", hist.to_csv(index=False).encode("utf-8"),
                           "prediction_history.csv", "text/csv", width="stretch")
        if h2.button("🗑️ Clear history", width="stretch"):
            st.session_state["history"] = []
            st.rerun()

    # -------------------------------------------------------------- about the model
    t, m = INFO["test"], INFO["best_model"]
    with st.expander(f"ℹ️ About the model: {m} + SMOTE (how it was trained and how good it is)"):
        st.markdown(f"""
- **Target:** `ever_donated` (Yes / No). **Inputs:** the 10 questions above.
- Donor-only questions (times donated, last place, type, result, months since last) are **not used**: only donors answer them,
  so they would give the answer away (data leakage).
- **Split:** {INFO['train_rows']} rows for training, {INFO['test_rows']} rows for testing (80/20, stratified).
- **SMOTE** balanced the training data only: {INFO['train_counts_before_smote']} → {INFO['train_counts_after_smote']}.
  The test set was not touched.
- **Model choice:** 7 algorithms compared with 5-fold cross-validation, chosen by **F1-macro** (best for imbalanced data);
  then tuned with GridSearchCV. Best settings: `{INFO['best_params']}`.
- **Feature selection:** correlation filter (largest |r| = {INFO['corr_max']:.2f}, nothing removed) and Random Forest
  importance. Using only the top 5 questions did not improve the score, so all 10 are kept.
""")
        a, b, c, d = st.columns(4)
        a.metric("Test accuracy", f"{t['accuracy'] * 100:.1f}%")
        b.metric("Balanced accuracy", f"{t['balanced_accuracy'] * 100:.1f}%")
        c.metric("F1-macro", f"{t['f1_macro'] * 100:.1f}%")
        d.metric("Non-donors found (recall 'No')", f"{t['recall_no'] * 100:.0f}%",
                 f"{(t['recall_no'] - t['baseline_recall_no']) * 100:+.0f} pts vs baseline")
        st.caption(f"Baseline 'always say Yes' gets {t['baseline_accuracy'] * 100:.1f}% accuracy but finds 0% of non-donors. "
                   f"Our model has lower accuracy because it really tries to find the non-donors. "
                   f"Without SMOTE the same model finds only {INFO['test_without_smote']['recall_no'] * 100:.0f}% of non-donors.")

        g1, g2 = st.columns(2)
        with g1:
            cm = INFO["confusion_matrix"]
            fig, ax = plt.subplots(figsize=(4, 3.3))
            import seaborn as sns
            sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=False, ax=ax,
                        xticklabels=["Yes", "No"], yticklabels=["Yes", "No"])
            ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix (test set)")
            st.pyplot(fig, width="stretch"); plt.close(fig)
        with g2:
            imp = pd.Series(INFO["importance"]).sort_values()
            fig, ax = plt.subplots(figsize=(4, 3.3))
            ax.barh(imp.index, imp.values, color="#B0122A")
            ax.set(title="Which questions matter most (RF importance)", xlabel="Importance")
            st.pyplot(fig, width="stretch"); plt.close(fig)

        comp = pd.DataFrame(INFO["cv_comparison"])
        comp["smote"] = comp["smote"].map({True: "Yes", False: "No"})
        comp = comp.rename(columns={"model": "Model", "smote": "SMOTE", "accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.",
                                    "f1_macro": "F1-macro", "recall_no": "Recall 'No'", "accuracy_std": "Acc. std"})
        st.markdown("**5-fold cross-validation: all models (training data)**")
        st.dataframe(comp.style.format({c: "{:.1%}" for c in ["Accuracy", "Balanced acc.", "F1-macro", "Recall 'No'", "Acc. std"]}),
                     width="stretch", hide_index=True)
        st.caption("Honest note: the survey answers are only weakly linked to donating (largest correlation 0.08), and 650 of "
                   "751 rows are synthetic, so no model can predict very accurately. The prediction is a guide, not a fact.")

st.divider()
st.caption("CSC649 group project · DermaDarah · UiTM Kampus Jasin · Built with Streamlit")
