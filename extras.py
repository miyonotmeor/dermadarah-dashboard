"""Extra interactive parts of the dashboard: Malaysia map, story mode, guess-first quiz, why-this-prediction, batch classify."""
import numpy as np
import pandas as pd
import plotly.express as px

# approximate centre of each state (for the bubble map)
STATE_LL = {"Johor": (1.95, 103.35), "Kedah": (6.12, 100.65), "Kelantan": (5.35, 102.05), "Melaka": (2.25, 102.30),
            "Negeri Sembilan": (2.75, 102.15), "Pahang": (3.80, 102.80), "Perak": (4.60, 101.05), "Perlis": (6.48, 100.22),
            "Pulau Pinang": (5.38, 100.30), "Sabah": (5.40, 117.00), "Sarawak": (2.40, 113.30), "Selangor": (3.30, 101.50),
            "Terengganu": (5.00, 103.00), "W.P. Kuala Lumpur": (3.14, 101.69), "W.P. Labuan": (5.30, 115.22),
            "W.P. Putrajaya": (2.93, 101.69)}


def state_map(view):
    g = view.groupby("state").agg(respondents=("id", "size"), donated=("ever_donated", lambda s: (s == "Yes").mean() * 100),
                                  willingness=("willingness", "median")).reset_index()
    g["lat"] = g.state.map(lambda s: STATE_LL.get(s, (np.nan, np.nan))[0])
    g["lon"] = g.state.map(lambda s: STATE_LL.get(s, (np.nan, np.nan))[1])
    g = g.dropna(subset=["lat"])
    fig = px.scatter_map(g, lat="lat", lon="lon", size="respondents", color="donated", hover_name="state", size_max=42,
                         color_continuous_scale=["#F4C2CA", "#E98A98", "#B0122A", "#6E0A1A"], range_color=[50, 90],
                         hover_data={"lat": False, "lon": False, "respondents": True, "donated": ":.0f",
                                     "willingness": ":.1f"},
                         labels={"donated": "% donated", "respondents": "Respondents", "willingness": "Median willingness"},
                         zoom=3.9, center={"lat": 4.0, "lon": 109.3}, map_style="carto-positron")
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0),
                      coloraxis_colorbar=dict(title="% donated", orientation="h", y=-0.02, yanchor="top", thickness=12, len=0.6))
    return fig, g.sort_values("donated", ascending=False)


# ------------------------------------------------------------------ story mode (for presenting)
STORY = [
    {"title": "1 · Who answered our survey?", "chart": "N-U1",
     "say": "We collected 751 responses on dermadarah.jomana.my: 101 real answers plus 650 synthetic rows. "
            "Ages range from 17 to 69, with a median of 41, so every adult age group is represented.",
     "bm": "751 responden, umur 17 hingga 69 tahun, median 41."},
    {"title": "2 · Most people have donated before", "chart": "C-U2",
     "say": "72% (542 people) have donated blood at least once, and 28% (209) never have. The 209 non-donors are the "
            "people a campaign should reach.",
     "bm": "72% pernah menderma; 28% belum pernah, inilah sasaran kempen."},
    {"title": "3 · Men donate more than women, in every group", "chart": "C-M1",
     "say": "77% of men have donated compared with 68% of women. The gap appears among students, civilians and "
            "police/army alike, so it is not caused by one group.",
     "bm": "Lelaki 77% berbanding perempuan 68%, dalam setiap kumpulan."},
    {"title": "4 · Donors are a little more willing to donate again", "chart": "N-B1",
     "say": "Willingness to donate in the next 6 months has a median of 6/10 for donors and 5/10 for non-donors. The "
            "difference is small: many non-donors are not against donating, they just have not started.",
     "bm": "Kesediaan penderma median 6/10, bukan penderma 5/10, beza kecil."},
    {"title": "5 · Weight stops some people from donating", "chart": "N-B3",
     "say": "74 respondents (40 women and 34 men) weigh under 45 kg, the minimum weight to donate in Malaysia. "
            "Women are also lighter on average (median 67 kg vs 70 kg for men).",
     "bm": "74 orang di bawah 45 kg, tidak layak menderma."},
    {"title": "6 · Type O is the most common, and some don't know their type", "chart": "C-B4",
     "say": "Type O is the most common (41%). 29 people don't know their blood type, and they are more common among "
            "non-donors (7%) than donors (3%), because donating tells you your type.",
     "bm": "Jenis O paling ramai (41%); 29 orang tidak tahu jenis darah."},
    {"title": "7 · Most donation attempts are accepted", "chart": "C-M2",
     "say": "89% of donors' last attempts were accepted, both at blood banks/hospitals and at mobile drives. Being "
            "turned away is not a common experience.",
     "bm": "89% percubaan terakhir diterima."},
    {"title": "8 · No single answer predicts donating", "chart": "N-M2",
     "say": "All correlations between the numerical answers are close to zero (largest |r| = 0.08). That is why our "
            "model in Tab 2 can only reach 62.9% accuracy: the answers are only weakly linked to donating.",
     "bm": "Semua korelasi hampir sifar (maksimum 0.08)."},
    {"title": "9 · Our recommendations", "chart": None,
     "say": "1) Target women and first-timers with clear eligibility info (weight 45 kg+, sleep, tattoo rules). "
            "2) Offer free blood-type checks at campaigns, since people who don't know their type are mostly non-donors. "
            "3) Turn medium willingness (5–6/10) into action with reminders and easy mobile drives. "
            "4) Collect more real responses (500+) to build a stronger model.",
     "bm": "Sasarkan wanita & penderma kali pertama, semakan jenis darah percuma, peringatan, kumpul lebih banyak data sebenar."},
]

# ------------------------------------------------------------------ guess-first quiz
QUIZ = [
    {"q": "What % of respondents have donated blood before?", "kind": "slider", "range": (0, 100), "unit": "%",
     "answer": lambda df: (df.ever_donated == "Yes").mean() * 100},
    {"q": "Who has donated more, men or women?", "kind": "choice", "options": ["Men", "Women", "About the same"],
     "answer": lambda df: "Men"},
    {"q": "Which blood type is the most common?", "kind": "choice", "options": ["A", "B", "O", "AB"],
     "answer": lambda df: df.blood_type.mode()[0]},
    {"q": "How many respondents weigh under 45 kg (too light to donate)?", "kind": "slider", "range": (0, 200), "unit": "",
     "answer": lambda df: int((df.weight_kg < 45).sum())},
    {"q": "What % of donors' last attempts were accepted?", "kind": "slider", "range": (0, 100), "unit": "%",
     "answer": lambda df: (df[df.ever_donated == "Yes"].last_result == "Accepted").mean() * 100},
]


# ------------------------------------------------------------------ why this prediction (decision path)
NICE_Q = {"age": "Age", "weight_kg": "Weight", "sleep_hours": "Sleep hours", "meds_days_per_month": "Medicine days",
          "willingness": "Willingness", "gender": "Gender", "state": "State", "category": "Group",
          "blood_type": "Blood type", "tattoo_12m": "Tattoo/piercing"}


def decision_path(model, info, row):
    """Return the yes/no questions the Decision Tree asked for this person, in plain words."""
    prep = model.named_steps["prep"]
    tree = model.named_steps["clf"].estimator_
    if not hasattr(tree, "tree_"):
        return None
    X = prep.transform(row[info["numeric"] + info["categorical"]])
    names = prep.get_feature_names_out()
    scaler = prep.named_transformers_["num"]
    num = list(info["numeric"])
    t = tree.tree_
    node, steps = 0, []
    while t.children_left[node] != -1:
        f, thr = t.feature[node], t.threshold[node]
        name = names[f].split("__", 1)[1]
        goes_left = X[0, f] <= thr
        if name in num:
            i = num.index(name)
            real = thr * scaler.scale_[i] + scaler.mean_[i]
            val = row[name].iloc[0]
            steps.append(f"{NICE_Q[name]} is {val:g}: {'at most' if goes_left else 'more than'} {real:.1f}")
        else:
            col = next(c for c in info["categorical"] if name.startswith(c + "_"))
            cat = name[len(col) + 1:]
            steps.append(f"{NICE_Q[col]} is {'not ' if goes_left else ''}{cat}")
        node = t.children_left[node] if goes_left else t.children_right[node]
    counts = t.value[node][0]
    share = counts / counts.sum()
    leaf = dict(zip(tree.classes_, share))
    return steps, leaf, int(t.n_node_samples[node])


TEMPLATE_COLS = ["age", "gender", "category", "state", "weight_kg", "blood_type", "sleep_hours", "meds_days_per_month",
                 "tattoo_12m", "willingness"]
