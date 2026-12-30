"""DermaDarah Dashboard: CSC649 group project (blood donation among Malaysians)

Tab 1  Data Visualisation:          the 16 EDA graphs (interactive Plotly or report version), filters, build-your-own chart.
Tab 2  Classification & Prediction: all input questions, one Classify button, the prediction result, what-if analysis.

Run:  streamlit run app.py
"""
import io
import json
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import smote_utils  # noqa: F401  (needed so joblib can load the SMOTE model)
from charts import CHART_FUNCS, NEEDS_DONORS
from charts_plotly import PAL_DON, PAL_G, PLOTLY_FUNCS, RED
from extras import QUIZ, STORY, TEMPLATE_COLS, decision_path, state_map

st.set_page_config(page_title="DermaDarah Dashboard", page_icon="🩸", layout="wide")

TEAM = ["Muhammad Amirrul Mukminin bin Reduaan (Leader)", "Nurina Syazwina binti Ahmad Kasiran",
        "Nur Aleeya Sofia binti Mohd Tarmizi", "Nur Ayuni Athirah binti Dahari"]
DATA = "blood_survey_2026-11-18_analysis.csv"
LEVEL = {"U": "Univariate", "B": "Bivariate", "M": "Multivariate"}
SECTIONS = {
    "🔢 Numerical data (8)": ["N-U1", "N-U2", "N-B1", "N-B2", "N-B3", "N-B4", "N-M1", "N-M2"],
    "🔤 Categorical data (8)": ["C-U1", "C-U2", "C-B1", "C-B2", "C-B3", "C-B4", "C-M1", "C-M2"],
}
NICE = {"age": "Age", "weight_kg": "Weight (kg)", "sleep_hours": "Sleep (hours)", "meds_days_per_month": "Medicine days / month",
        "willingness": "Willingness (1–10)", "times_donated": "Times donated", "months_since_last": "Months since last donation",
        "gender": "Gender", "state": "State", "category": "Respondent group", "blood_type": "Blood type",
        "tattoo_12m": "Tattoo/piercing (12 months)", "ever_donated": "Ever donated", "last_location": "Last donation place",
        "last_type": "Last donation type", "last_result": "Last result"}
NUM_COLS = ["age", "weight_kg", "sleep_hours", "meds_days_per_month", "willingness", "times_donated", "months_since_last"]
CAT_COLS = ["ever_donated", "gender", "category", "blood_type", "state", "tattoo_12m", "last_location", "last_type", "last_result"]


# ------------------------------------------------------------------ loading (cached, Modules 6–7)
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
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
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


@st.cache_data(show_spinner=False, max_entries=400)
def static_png(code, key, _view):
    """Report-version chart as PNG, cached per filter combination so it is drawn only once."""
    fig, caption = CHART_FUNCS[code](_view)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue(), caption


@st.cache_data(show_spinner=False, max_entries=400)
def plotly_json(code, key, _view):
    return PLOTLY_FUNCS[code](_view).to_json()


df = load_data()
TEXT = load_text()
model, INFO = load_model()

st.markdown("""
<style>
:root { --ease-out: cubic-bezier(0.23, 1, 0.32, 1); }
.result-yes {background:#FCE8EB;border-left:8px solid #B0122A;padding:18px 22px;border-radius:10px;}
.result-no  {background:#EEF0F3;border-left:8px solid #5A5A60;padding:18px 22px;border-radius:10px;}
.result-big {font-size:1.7rem;font-weight:700;margin:0;}
.bm {color:#6b6b70;font-size:0.9rem;}
.probbar {height:14px;border-radius:7px;background:#EEF0F3;overflow:hidden;margin:10px 0 2px;}
.probbar > div {height:100%;border-radius:7px;background:linear-gradient(90deg,#E98A98,#B0122A);}
.hero-drop {display:inline-block;}
.treestep {background:#FFF7F8;border:1px solid #F3D3D9;border-radius:8px;padding:8px 12px;margin:6px 0;}
@keyframes fadeUp   { from { opacity:0; transform:translateY(18px); } to { opacity:1; transform:none; } }
@keyframes popIn    { from { opacity:0; transform:scale(0.96); } to { opacity:1; transform:none; } }
@keyframes grow     { from { width:0; } }
@keyframes beat     { 0%,100% { transform:scale(1); } 15% { transform:scale(1.18); } 30% { transform:scale(1); } 45% { transform:scale(1.12); } }
@media (prefers-reduced-motion: no-preference) {
  /* page title and the drop that "beats" like a heart */
  h1 { animation: fadeUp 700ms var(--ease-out) both; }
  .hero-drop { animation: beat 1.6s ease-in-out 600ms 2; }
  /* each chart card rises in, one after another */
  div[data-testid="stVerticalBlockBorderWrapper"] { animation: fadeUp 600ms var(--ease-out) both; }
  div[data-testid="stColumn"]:nth-child(2) div[data-testid="stVerticalBlockBorderWrapper"] { animation-delay: 80ms; }
  div[data-testid="stPlotlyChart"], div[data-testid="stImage"] { animation: fadeUp 700ms var(--ease-out) 120ms both; }
  /* prediction result pops in, probability bar fills */
  .result-yes, .result-no { animation: popIn 450ms var(--ease-out) both; }
  .probbar > div { animation: grow 1100ms var(--ease-out) 200ms both; }
  .treestep { animation: fadeUp 450ms var(--ease-out) both; }
  div[data-testid="stAlert"] { animation: fadeUp 450ms var(--ease-out) both; }
  /* tabs and expanders slide their content in */
  div[data-baseweb="tab-panel"] > div { animation: fadeUp 450ms var(--ease-out) both; }
  details[open] > div { animation: fadeUp 350ms var(--ease-out) both; }
  /* buttons: press feedback */
  button { transition: transform 140ms var(--ease-out), filter 140ms var(--ease-out); }
  button:active { transform: scale(0.97); }
}
@media (hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference) {
  div[data-testid="stVerticalBlockBorderWrapper"] { transition: transform 200ms var(--ease-out), box-shadow 200ms var(--ease-out); }
  div[data-testid="stVerticalBlockBorderWrapper"]:hover { transform: translateY(-3px); box-shadow: 0 10px 28px rgb(176 18 42 / 0.10); }
  button:hover { filter: brightness(1.05); }
}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ header
st.markdown("<h1><span class='hero-drop'>🩸</span> DermaDarah Dashboard</h1>", unsafe_allow_html=True)
st.markdown("**Blood donation among Malaysians: survey insights and a donor classifier**  \n"
            "<span class='bm'>Papan pemuka DermaDarah: hasil kaji selidik dan model klasifikasi penderma</span>",
            unsafe_allow_html=True)
with st.expander("👥 Group members · CSC649 Data Science · UiTM Kampus Jasin"):
    for name in TEAM:
        st.write("•", name)
    st.caption(f"Data: dermadarah.jomana.my survey · {len(df)} respondents (101 real answers + 650 synthetic rows, "
               "as explained in our EDA report)")

def kpi_cards(cards):
    """KPI row whose numbers count up (an HTML component, so it can run a small script)."""
    items = "".join(
        f"<div class='c' style='animation-delay:{i * 60}ms'><div class='l'>{lab}</div>"
        f"<div class='v'><span {'data-n=' + repr(str(val)) if isinstance(val, (int, float, np.integer, np.floating)) else ''}>{val}</span>{suf}</div>"
        f"<div class='s'>{sub}</div></div>" for i, (lab, val, suf, sub) in enumerate(cards))
    html = f"""
<style>
body {{ margin:0; font-family:"Source Sans Pro",Arial,sans-serif; color:#1F1F24; }}
.row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; padding:2px 2px 8px; }}
.c {{ background:#FFF7F8; border:1px solid #F3D3D9; border-radius:12px; padding:12px 16px; }}
.l {{ font-size:13px; color:#6b6b70; }} .v {{ font-size:30px; font-weight:700; line-height:1.25; color:#B0122A; }}
.s {{ font-size:12px; color:#8E8E93; }}
@keyframes up {{ from {{ opacity:0; transform:translateY(14px); }} to {{ opacity:1; transform:none; }} }}
@media (prefers-reduced-motion: no-preference) {{ .c {{ animation: up 600ms cubic-bezier(0.23,1,0.32,1) both; }} }}
</style>
<div class="row">{items}</div>
<script>
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
document.querySelectorAll("[data-n]").forEach(el => {{
  const end = parseFloat(el.dataset.n), dec = (el.dataset.n.split(".")[1] || "").length;
  if (calm || !isFinite(end)) return;
  const t0 = performance.now(), dur = 1100;
  const step = t => {{ const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
    el.textContent = (end * e).toFixed(dec); if (p < 1) requestAnimationFrame(step); }};
  el.textContent = (0).toFixed(dec); requestAnimationFrame(step);
}});
</script>"""
    if hasattr(st, "iframe"):   # newer Streamlit
        st.iframe(html, height="content")
    else:
        st.components.v1.html(html, height=118)


# ------------------------------------------------------------------ sidebar filters (for Tab 1)
FILTER_KEYS = ["f_gender", "f_cat", "f_state", "f_age", "f_don"]
a_min, a_max = int(df.age.min()), int(df.age.max())


def reset_filters():
    for k in FILTER_KEYS:
        st.session_state.pop(k, None)


st.sidebar.header("🔎 Filters (Tab 1)")
st.sidebar.caption("Every chart and number redraws for the respondents you choose. Leave a box empty to include everyone.")
f_gender = st.sidebar.multiselect("Gender", sorted(df.gender.unique()), placeholder="All genders", key="f_gender")
f_cat = st.sidebar.multiselect("Respondent group", ["Student", "Civilian", "Police or Army"], placeholder="All groups", key="f_cat")
f_state = st.sidebar.multiselect("State", sorted(df.state.unique()), placeholder="All states", key="f_state")
f_age = st.sidebar.slider("Age range", a_min, a_max, (a_min, a_max), key="f_age")
f_don = st.sidebar.radio("Donation experience", ["Everyone", "Donated before (Yes)", "Never donated (No)"], key="f_don")
st.sidebar.button("↺ Reset filters", on_click=reset_filters, width="stretch")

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
FKEY = json.dumps([sorted(f_gender), sorted(f_cat), sorted(f_state), list(f_age), f_don])
st.sidebar.markdown(f"**Showing {len(view)} of {len(df)} respondents**")
st.sidebar.progress(len(view) / len(df))

tab1, tab2 = st.tabs(["📊 Data Visualisation", "🤖 Classification & Prediction"])

# ================================================================== TAB 1
with tab1:
    full_yes = (df.ever_donated == "Yes").mean() * 100
    if len(view):
        yes = (view.ever_donated == "Yes").mean() * 100
        cards = [("Respondents", len(view), "", f"of {len(df)}" if filtered else "all respondents"),
                 ("Donated before", int(round(yes)), "%", f"{yes - full_yes:+.0f} pts vs all" if filtered else "of respondents"),
                 ("Median age", int(round(view.age.median())), "", "years"),
                 ("Median willingness", (lambda v: int(v) if float(v).is_integer() else round(float(v), 1))(view.willingness.median()), "/10", "to donate in 6 months"),
                 ("Most common blood type", view.blood_type.mode()[0], "", f"{(view.blood_type == view.blood_type.mode()[0]).mean() * 100:.0f}% of respondents")]
    else:
        cards = [("Respondents", 0, "", "match the filters")]
    kpi_cards(cards)
    if len(view) < 5:
        st.warning("Too few respondents match these filters (fewer than 5). Please widen the filters in the sidebar, or press **Reset filters**.")
    else:
        c1, c2, c3 = st.columns([1.3, 1.3, 1])
        style = c1.segmented_control("Chart style", ["✨ Interactive", "🖼️ Report version"], default="✨ Interactive",
                                     help="Interactive: hover for exact values, drag to zoom, click legend items to hide them, "
                                          "double-click to reset. Report version: the same charts as in our EDA report.")
        layout = c2.segmented_control("Layout", ["Grid (2 per row)", "One at a time"], default="Grid (2 per row)")
        show_text = c3.toggle("Research question & finding", value=True)
        style = style or "✨ Interactive"
        layout = layout or "Grid (2 per row)"
        if style.startswith("✨"):
            st.caption("💡 Hover over any bar, point or cell for exact numbers · drag to zoom · click a legend item to hide it · "
                       "double-click to reset · camera icon (top right of a chart) saves it as PNG.")
        if filtered:
            st.info("Filters are on. The written findings describe the full data set (n = 751); the charts and numbers show "
                    "your filtered respondents.")

        def draw(code):
            t = TEXT[code]
            with st.container(border=True):
                st.markdown(f"**{t['n']}. {code} · {t['title']}**  \n"
                            f"<span class='bm'>{t['type']} · {LEVEL[code[2]]} · columns: {t['columns']}</span>",
                            unsafe_allow_html=True)
                if code in NEEDS_DONORS and (view.ever_donated == "Yes").sum() < 5:
                    st.info("This chart uses answers that only donors give, and the current filters leave fewer than 5 donors. "
                            "Choose 'Everyone' or 'Donated before' to see it.")
                    return
                try:
                    if style.startswith("✨"):
                        st.plotly_chart(go.Figure(json.loads(plotly_json(code, FKEY, view))), width="stretch",
                                        key=f"pl_{code}", config={"displaylogo": False})
                    else:
                        png, caption = static_png(code, FKEY, view)
                        st.image(png, width="stretch")
                        st.caption(caption)
                except Exception as e:  # never break the whole dashboard because of one chart
                    st.warning(f"This chart can't be drawn for the current filters ({type(e).__name__}).")
                    return
                if show_text:
                    with st.expander("Research question & finding"):
                        st.markdown(f"**Research question:** {t['question']}")
                        st.markdown(f"**Why this chart:** {t['why']}")
                        st.markdown(f"**Finding (full data, n = 751):** {t['interpretation']}")

        sub = st.tabs(["📖 Story mode"] + list(SECTIONS) + ["🗺️ Map", "🧠 Guess first", "🔬 Explore: build your own chart",
                                                           "📄 Data table"])
        # ---------- story mode: the key findings one step at a time (use it to present)
        with sub[0]:
            st.session_state.setdefault("story_i", 0)
            n = len(STORY)

            def go_step(i):
                st.session_state.story_i = st.session_state.story_jump = max(0, min(n - 1, i))

            i = st.session_state.story_i
            step = STORY[i]
            st.progress((i + 1) / n, text=f"Step {i + 1} of {n} · uses all 751 respondents (filters don't apply here)")
            with st.container(border=True):
                st.markdown(f"### {step['title']}")
                left, right = st.columns([1.6, 1]) if step["chart"] else (st.container(), None)
                if step["chart"]:
                    with left:
                        st.plotly_chart(go.Figure(json.loads(plotly_json(step["chart"], "full", df))), width="stretch",
                                        key=f"story_{i}", config={"displaylogo": False})
                    box = right
                else:
                    box = left
                with box:
                    st.markdown("**🎤 What to say:**")
                    st.markdown(step["say"])
                    st.markdown(f"<span class='bm'>🇲🇾 {step['bm']}</span>", unsafe_allow_html=True)
                    if step["chart"]:
                        st.caption(f"Chart {TEXT[step['chart']]['n']} · {step['chart']} · {TEXT[step['chart']]['type']}")
            n1, n2, n3 = st.columns([1, 2, 1])
            n1.button("◀ Previous", on_click=go_step, args=(i - 1,), disabled=i == 0, width="stretch", key="story_prev")
            st.session_state.setdefault("story_jump", i)
            n2.select_slider("Jump to step", options=list(range(n)), key="story_jump", label_visibility="collapsed",
                             format_func=lambda k: STORY[k]["title"], on_change=lambda: go_step(st.session_state.story_jump))
            n3.button("Next ▶", on_click=go_step, args=(i + 1,), disabled=i == n - 1, width="stretch", type="primary",
                      key="story_next")

        for stab, (sec, codes) in zip(sub[1:3], SECTIONS.items()):
            with stab:
                levels = st.pills("Analysis level", list(LEVEL.values()), default=list(LEVEL.values()),
                                  selection_mode="multi", key=f"lvl_{sec}")
                codes = [c for c in codes if LEVEL[c[2]] in (levels or [])]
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

        # ---------- map
        with sub[3]:
            st.markdown("Bubble size = number of respondents in the state · colour = % who have donated. Hover a bubble for "
                        "details, scroll to zoom, drag to move. The sidebar filters apply.")
            mfig, mtab = state_map(view)
            st.plotly_chart(mfig, width="stretch", key="map", config={"displaylogo": False, "scrollZoom": True})
            top, low = mtab.iloc[0], mtab.iloc[-1]
            st.caption(f"Highest: {top.state} ({top.donated:.0f}% donated, n = {top.respondents}) · Lowest: {low.state} "
                       f"({low.donated:.0f}%, n = {low.respondents}). Small states have few respondents, so treat these "
                       "differences with care.")

        # ---------- guess first quiz
        with sub[4]:
            st.markdown("Guess before you look! Good to start the presentation: ask the audience, then reveal. "
                        "<span class='bm'>Teka dahulu, kemudian tekan Reveal.</span> (Uses all 751 respondents.)",
                        unsafe_allow_html=True)
            st.session_state.setdefault("quiz_done", {})
            for qi, q in enumerate(QUIZ):
                with st.container(border=True):
                    st.markdown(f"**Q{qi + 1}. {q['q']}**")
                    a, b = st.columns([3, 1])
                    if q["kind"] == "slider":
                        guess = a.slider("Your guess", *q["range"], value=(q["range"][0] + q["range"][1]) // 2, key=f"qz{qi}",
                                         label_visibility="collapsed")
                    else:
                        guess = a.radio("Your guess", q["options"], key=f"qz{qi}", horizontal=True, index=None,
                                        label_visibility="collapsed")
                    if b.button("Reveal", key=f"qzb{qi}", width="stretch", disabled=guess is None):
                        st.session_state.quiz_done[qi] = guess
                    if qi in st.session_state.quiz_done:
                        g, ans = st.session_state.quiz_done[qi], q["answer"](df)
                        if q["kind"] == "slider":
                            off = abs(g - ans)
                            (st.success if off <= 5 else st.info)(
                                f"Answer: **{ans:.0f}{q['unit']}** · you guessed {g}{q['unit']} "
                                f"({'very close! 🎯' if off <= 5 else f'off by {off:.0f}'})")
                        else:
                            (st.success if g == ans else st.error)(f"Answer: **{ans}** · you guessed {g} "
                                                                   f"{'✅' if g == ans else '❌'}")
            done = st.session_state.quiz_done
            if done:
                right = sum(1 for qi, g in done.items() if (abs(g - QUIZ[qi]['answer'](df)) <= 5 if QUIZ[qi]['kind'] == 'slider'
                                                             else g == QUIZ[qi]['answer'](df)))
                st.markdown(f"**Score: {right} / {len(done)}** answered so far")
                if len(done) == len(QUIZ) and right == len(QUIZ):
                    st.balloons()
                if st.button("↺ Play again", key="qz_reset"):
                    st.session_state.quiz_done = {}
                    for qi in range(len(QUIZ)):
                        st.session_state.pop(f"qz{qi}", None)
                    st.rerun()

        # ---------- build your own chart
        with sub[5]:
            st.markdown("Pick any two survey questions and see how they relate, for the respondents chosen in the sidebar.")
            e1, e2, e3, e4 = st.columns(4)
            xcol = e1.selectbox("X axis", NUM_COLS + CAT_COLS, index=NUM_COLS.index("willingness"), format_func=NICE.get, key="ex_x")
            ycol = e2.selectbox("Y axis (optional)", ["(count)"] + NUM_COLS, index=0,
                                format_func=lambda c: "Count of respondents" if c == "(count)" else NICE[c], key="ex_y")
            ccol = e3.selectbox("Colour by", ["(none)"] + [c for c in CAT_COLS if c != xcol], index=1,
                                format_func=lambda c: "No colour" if c == "(none)" else NICE[c], key="ex_c")
            play = e4.selectbox("▶ Animate through", ["(none)", "category", "gender", "blood_type", "state", "ever_donated"],
                                format_func=lambda c: "No animation" if c == "(none)" else NICE[c], key="ex_play",
                                help="Adds a Play button under the chart that steps through each group one by one.")
            d = view.dropna(subset=[c for c in [xcol, None if ycol == "(count)" else ycol] if c])
            anim = {} if play == "(none)" or play in (xcol, ccol) else {"animation_frame": play}
            if anim:
                d = d.sort_values(play)
            color = None if ccol == "(none)" else ccol
            cmap = PAL_DON if color == "ever_donated" else PAL_G if color == "gender" else None
            labels = {c: NICE.get(c, c) for c in d.columns}
            if ycol == "(count)":
                if xcol in NUM_COLS:
                    fig = px.histogram(d, x=xcol, color=color, color_discrete_map=cmap, barmode="group", labels=labels,
                                       color_discrete_sequence=px.colors.qualitative.Safe, **anim)
                else:
                    fig = px.histogram(d, x=xcol, color=color, color_discrete_map=cmap, barmode="group", labels=labels,
                                       color_discrete_sequence=px.colors.qualitative.Safe, text_auto=True, **anim
                                       ).update_xaxes(categoryorder="total descending")
            elif xcol in NUM_COLS:
                fig = px.scatter(d, x=xcol, y=ycol, color=color, color_discrete_map=cmap, opacity=0.6, labels=labels,
                                 hover_data=["gender", "category", "state"], color_discrete_sequence=px.colors.qualitative.Safe,
                                 range_x=[d[xcol].min() - 1, d[xcol].max() + 1], range_y=[d[ycol].min() - 1, d[ycol].max() + 1], **anim)
                fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1)))
            else:
                fig = px.box(d, x=xcol, y=ycol, color=color, color_discrete_map=cmap, labels=labels, points="outliers",
                             color_discrete_sequence=px.colors.qualitative.Safe, **anim)
            fig.update_layout(template="plotly_white", height=520, legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
            if anim:
                if ycol == "(count)":   # keep the y axis still while the frames play
                    top = d.groupby([play, xcol] + ([color] if color else [])).size().max()
                    fig.update_yaxes(range=[0, top * 1.15])
                fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 1200
                fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 600
                st.caption("Press ▶ under the chart to play through each group, or drag the slider.")
            st.plotly_chart(fig, width="stretch", key="explore", config={"displaylogo": False})
            if xcol in ("times_donated", "months_since_last", "last_location", "last_type", "last_result") or \
                    ycol in ("times_donated", "months_since_last"):
                st.caption("Note: donation-history questions are answered by donors only, so non-donors are not in this chart.")
            if xcol in NUM_COLS and ycol in NUM_COLS and len(d) > 2:
                st.caption(f"Pearson correlation r = {d[[xcol, ycol]].corr().iloc[0, 1]:.2f} (n = {len(d)})")

        with sub[6]:
            st.dataframe(view, width="stretch", hide_index=True, height=420)
            st.download_button("⬇️ Download filtered data (CSV)", view.to_csv(index=False).encode("utf-8"),
                               "dermadarah_filtered.csv", "text/csv")

# ================================================================== TAB 2
opts, rng = INFO["options"], INFO["ranges"]
FORM_DEFAULTS = {"in_age": int(rng["age"][2]), "in_gender": opts["gender"][0], "in_category": opts["category"][0],
                 "in_state": opts["state"][0], "in_weight": float(rng["weight_kg"][2]), "in_blood": opts["blood_type"][0],
                 "in_sleep": float(rng["sleep_hours"][2]), "in_meds": int(rng["meds_days_per_month"][2]),
                 "in_tattoo": opts["tattoo_12m"][0], "in_will": int(rng["willingness"][2])}
for _k, _v in FORM_DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def fill_from(row):
    st.session_state.update({"in_age": int(row.age), "in_gender": row.gender, "in_category": row.category, "in_state": row.state,
                             "in_weight": float(row.weight_kg), "in_blood": row.blood_type, "in_sleep": float(row.sleep_hours),
                             "in_meds": int(row.meds_days_per_month), "in_tattoo": row.tattoo_12m, "in_will": int(row.willingness)})


def load_random():
    row = df.sample(1).iloc[0]
    fill_from(row)
    st.session_state["sample_truth"] = (int(row["id"]), row["ever_donated"])
    st.session_state["auto_classify"] = True


def load_defaults():
    st.session_state.update(FORM_DEFAULTS)
    st.session_state.pop("sample_truth", None)


def predict_row(row):
    row = row[INFO["numeric"] + INFO["categorical"]]   # same columns, same order as training
    pred = model.predict(row)[0]
    return pred, dict(zip(model.classes_, model.predict_proba(row)[0]))


@st.fragment   # Tab 2 reruns on its own, so pressing Classify does not redraw the 16 charts in Tab 1
def tab2_body():
    st.subheader("Will this person be a blood donor?")
    st.markdown("Fill in the answers and press **Classify**. The trained model predicts whether the person "
                "**has donated blood before** (Yes / No).  \n<span class='bm'>Isi jawapan dan tekan Classify untuk "
                "mendapatkan ramalan.</span>", unsafe_allow_html=True)
    b1, b2, _ = st.columns([1.2, 1, 2])
    b1.button("🎲 Try a real survey respondent", on_click=load_random, width="stretch",
              help="Fills the form with a random respondent from the survey and classifies them, so you can compare the "
                   "model's answer with what they really said.")
    b2.button("↺ Clear answers", on_click=load_defaults, width="stretch")

    with st.form("classify_form"):
        st.markdown("**About the person**")
        a, b, c = st.columns(3)
        a.number_input("1. Age (years)", min_value=17, max_value=80, step=1, key="in_age")
        b.selectbox("2. Gender", opts["gender"], key="in_gender")
        c.selectbox("3. Respondent group", opts["category"], key="in_category")
        a, b, c = st.columns(3)
        a.selectbox("4. State", opts["state"], key="in_state")
        b.number_input("5. Weight (kg)", min_value=30.0, max_value=200.0, step=0.5, key="in_weight")
        c.selectbox("6. Blood type", opts["blood_type"], key="in_blood")
        st.markdown("**Health and attitude**")
        a, b = st.columns(2)
        a.slider("7. Usual sleep per night (hours)", 0.0, 12.0, step=0.5, key="in_sleep")
        b.slider("8. Days per month taking medicine", 0, 31, key="in_meds")
        a, b = st.columns(2)
        a.radio("9. Tattoo or piercing in the last 12 months?", opts["tattoo_12m"], horizontal=True, key="in_tattoo")
        b.slider("10. Willingness to donate in the next 6 months (1 = not at all, 10 = very)", 1, 10, key="in_will")
        submitted = st.form_submit_button("🔍 Classify", type="primary", width="stretch")

    if st.session_state.pop("auto_classify", False):
        submitted = True
    if submitted:
        s = st.session_state
        row = pd.DataFrame([{"age": s.in_age, "weight_kg": s.in_weight, "sleep_hours": s.in_sleep, "meds_days_per_month": s.in_meds,
                             "willingness": s.in_will, "gender": s.in_gender, "state": s.in_state, "category": s.in_category,
                             "blood_type": s.in_blood, "tattoo_12m": s.in_tattoo}])
        pred, proba = predict_row(row)
        conf = proba[pred] * 100

        r1, r2 = st.columns([1.3, 1])
        with r1:
            if pred == "Yes":
                st.markdown("<div class='result-yes'><p class='result-big'>🩸 Prediction: DONOR (Yes)</p>"
                            "This person is predicted to <b>have donated blood before</b>.<br>"
                            "<span class='bm'>Ramalan: pernah menderma darah.</span></div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-no'><p class='result-big'>⚪ Prediction: NON-DONOR (No)</p>"
                            "This person is predicted to <b>never have donated blood</b>, a good person to encourage.<br>"
                            "<span class='bm'>Ramalan: belum pernah menderma darah.</span></div>", unsafe_allow_html=True)
            truth = s.pop("sample_truth", None)   # shown once, for the random respondent only
            if truth:
                ok = truth[1] == pred
                (st.success if ok else st.error)(
                    f"Survey respondent #{truth[0]} really answered **{truth[1]}**: the model was "
                    f"**{'right ✅' if ok else 'wrong ❌'}** this time.")
            st.markdown(f"<div class='bm'>Chance of being a donor: <b>{proba['Yes'] * 100:.0f}%</b></div>"
                        f"<div class='probbar'><div style='width:{proba['Yes'] * 100:.1f}%'></div></div>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Model confidence", f"{conf:.0f}%")
            m2.metric("Chance of 'Yes'", f"{proba['Yes'] * 100:.0f}%")
            m3.metric("Chance of 'No'", f"{proba['No'] * 100:.0f}%")
        with r2:
            g = go.Figure(go.Indicator(mode="gauge+number", value=proba["Yes"] * 100, number={"suffix": "%"},
                                       title={"text": "Donor probability"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED},
                                              "steps": [{"range": [0, 50], "color": "#EEF0F3"}, {"range": [50, 100], "color": "#FCE8EB"}],
                                              "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
            g.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(g, width="stretch", key="gauge", config={"displayModeBar": False})

        path = decision_path(model, INFO, row)
        if path:
            steps, leaf, n_leaf = path
            with st.expander("🌳 Why this prediction? The questions the Decision Tree asked", expanded=True):
                for j, txt in enumerate(steps, 1):
                    st.markdown(f"<div style='animation-delay:{j * 90}ms' class='treestep'>"
                                f"<b>{j}.</b> {txt} &nbsp;→</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='treestep' style='animation-delay:{(len(steps) + 1) * 90}ms'><b>Result:</b> in the "
                            f"training data, people who reached this point were <b>{leaf['Yes'] * 100:.0f}% donors</b> and "
                            f"{leaf['No'] * 100:.0f}% non-donors (after SMOTE balancing, {n_leaf} rows), so the model says "
                            f"<b>{pred}</b>.</div>", unsafe_allow_html=True)
                st.caption("Numbers like 'at most 6.1' are the cut points the tree learned from the training data.")

        notes = []
        if s.in_weight < 45: notes.append("Weight is under 45 kg, the minimum for donating in Malaysia.")
        if s.in_age < 18: notes.append("Under 18: donors aged 17 need parental consent.")
        if s.in_tattoo == "Yes": notes.append("A tattoo or piercing in the last 12 months means waiting before donating.")
        if s.in_sleep < 5: notes.append("Less than 5 hours of sleep: donors should sleep well the night before.")
        if notes:
            st.warning("**Eligibility reminders** (from the donation rules, not from the model):  \n" + "  \n".join("• " + n for n in notes))

        # what-if: change one answer, keep the rest
        with st.expander("🔁 What if? See how the prediction changes when one answer changes", expanded=True):
            WHAT = {"willingness": ("Willingness (1–10)", np.arange(1, 11)), "age": ("Age", np.arange(17, 71)),
                    "weight_kg": ("Weight (kg)", np.arange(40, 121, 2)), "sleep_hours": ("Sleep (hours)", np.arange(3, 11, 0.5)),
                    "meds_days_per_month": ("Medicine days / month", np.arange(0, 31))}
            wv = st.segmented_control("Change this answer", list(WHAT), default="willingness", format_func=lambda c: WHAT[c][0],
                                      key="what_var") or "willingness"
            vals = WHAT[wv][1]
            grid = pd.concat([row] * len(vals), ignore_index=True)
            grid[wv] = vals
            p = model.predict_proba(grid[INFO["numeric"] + INFO["categorical"]])[:, list(model.classes_).index("Yes")] * 100
            wf = go.Figure(go.Scatter(x=vals, y=p, mode="lines+markers", line=dict(color=RED, width=2), marker=dict(size=8),
                                      hovertemplate=WHAT[wv][0] + " %{x}<br><b>%{y:.0f}% chance of donor</b><extra></extra>"))
            wf.add_hline(y=50, line_dash="dash", line_color="#8E8E93", annotation_text="50%: above = predicted donor")
            wf.add_vline(x=float(row[wv].iloc[0]), line_color="black", line_width=1,
                         annotation_text="this person", annotation_position="top")
            wf.update_layout(template="plotly_white", height=320, yaxis=dict(range=[0, 100], title="Chance of 'Yes' (%)"),
                             xaxis_title=WHAT[wv][0], margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(wf, width="stretch", key="whatif", config={"displaylogo": False})
            st.caption("All other answers stay the same. A flat line means this answer does not change the model's decision.")

        st.session_state.setdefault("history", []).append(
            {"time": datetime.now().strftime("%H:%M:%S"), **row.iloc[0].to_dict(), "prediction": pred,
             "confidence_%": round(conf, 1), "real_answer": (truth or (None, ""))[1]})

    if st.session_state.get("history"):
        st.markdown("#### 🗂️ Prediction history (this session)")
        hist = pd.DataFrame(st.session_state["history"])
        st.dataframe(hist, width="stretch", hide_index=True)
        h1, h2 = st.columns(2)
        h1.download_button("⬇️ Download history (CSV)", hist.to_csv(index=False).encode("utf-8"),
                           "prediction_history.csv", "text/csv", width="stretch")
        if h2.button("🗑️ Clear history", width="stretch"):
            st.session_state["history"] = []
            st.rerun(scope="fragment")

    # -------------------------------------------------------------- many people at once
    with st.expander("📤 Classify many people at once (upload a CSV)"):
        tmpl = df[TEMPLATE_COLS].head(5)
        st.download_button("⬇️ Download a template CSV (5 example rows)", tmpl.to_csv(index=False).encode("utf-8"),
                           "classify_template.csv", "text/csv")
        up = st.file_uploader("Upload a CSV with the same 10 columns", type="csv", key="batch_up")
        if up is not None:
            try:
                bdf = pd.read_csv(up)
                bdf.columns = [c.strip().lstrip("\ufeff") for c in bdf.columns]
                missing = [c for c in TEMPLATE_COLS if c not in bdf.columns]
                if missing:
                    st.error(f"Missing columns: {', '.join(missing)}. Use the template.")
                else:
                    X = bdf[INFO["numeric"] + INFO["categorical"]]
                    bdf["prediction"] = model.predict(X)
                    bdf["chance_yes_%"] = (model.predict_proba(X)[:, list(model.classes_).index("Yes")] * 100).round(1)
                    c1, c2 = st.columns([2, 1])
                    c1.dataframe(bdf, width="stretch", hide_index=True)
                    vc = bdf.prediction.value_counts()
                    pie = go.Figure(go.Pie(labels=vc.index, values=vc.values, hole=0.55,
                                           marker=dict(colors=[PAL_DON.get(k, "#999") for k in vc.index])))
                    pie.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), showlegend=True)
                    c2.plotly_chart(pie, width="stretch", key="batch_pie")
                    st.download_button("⬇️ Download predictions", bdf.to_csv(index=False).encode("utf-8"),
                                       "predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Could not read this file ({type(e).__name__}). Please use the template.")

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
            cm = np.array(INFO["confusion_matrix"])
            fig = go.Figure(go.Heatmap(z=cm, x=["Predicted Yes", "Predicted No"], y=["Actual Yes", "Actual No"], colorscale="Reds",
                                       text=cm, texttemplate="%{text}", showscale=False, xgap=3, ygap=3,
                                       hovertemplate="%{y} · %{x}<br><b>%{z} people</b><extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="Confusion matrix (test set, 151 people)", height=330, template="plotly_white",
                              margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch", key="cm")
        with g2:
            imp = pd.Series(INFO["importance"]).sort_values()
            fig = go.Figure(go.Bar(x=imp.values, y=[NICE.get(i, i) for i in imp.index], orientation="h", marker_color=RED,
                                   hovertemplate="%{y}<br><b>importance %{x:.3f}</b><extra></extra>"))
            fig.update_layout(title="Which questions matter most (RF importance)", height=330, template="plotly_white",
                              margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch", key="imp")
        comp = pd.DataFrame(INFO["cv_comparison"])
        comp["smote"] = comp["smote"].map({True: "Yes", False: "No"})
        comp = comp.rename(columns={"model": "Model", "smote": "SMOTE", "accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.",
                                    "f1_macro": "F1-macro", "recall_no": "Recall 'No'", "accuracy_std": "Acc. std"})
        st.markdown("**5-fold cross-validation: all models (training data)** · click a column title to sort")
        st.dataframe(comp, width="stretch", hide_index=True, column_config={
            c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
            for c in ["Accuracy", "Balanced acc.", "F1-macro", "Recall 'No'"]})
        st.caption("Honest note: the survey answers are only weakly linked to donating (largest correlation 0.08), and 650 of "
                   "751 rows are synthetic, so no model can predict very accurately. The prediction is a guide, not a fact.")


with tab2:
    tab2_body()

st.divider()
st.caption("CSC649 group project · DermaDarah · UiTM Kampus Jasin · Built with Streamlit")
