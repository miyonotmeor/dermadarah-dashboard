"""The 16 EDA charts from our Task 22.1 report, as functions for the dashboard.

Same chart types, colours and settings as EDA_16_Charts.ipynb. Every function takes the
(filtered) data and returns a matplotlib figure, so the charts redraw when the sidebar filters change.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
RED, GREY = "#B0122A", "#8E8E93"
PAL_G = {"Male": "#3A6EA5", "Female": "#D6608B"}


def donors_of(df):
    return df[df["ever_donated"] == "Yes"]


def stacked100(data, x, hue, ax, x_order=None, hue_order=None, colors=None, title=""):
    """100% stacked bar: the share of each `hue` answer inside every `x` group, with group sizes (n)."""
    ct = pd.crosstab(data[x], data[hue])
    if x_order: ct = ct.reindex([v for v in x_order if v in ct.index])
    if hue_order: ct = ct.reindex(columns=[v for v in hue_order if v in ct.columns])
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    pct.plot(kind="bar", stacked=True, ax=ax, color=colors[:pct.shape[1]] if colors else None, edgecolor="white", width=0.7)
    for i, (g, row) in enumerate(pct.iterrows()):
        bottom = 0
        for v in row:
            if v >= 7: ax.text(i, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            bottom += v
        ax.text(i, 101.5, f"n={ct.loc[g].sum()}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 110); ax.set_ylabel("Percentage within group (%)"); ax.set_title(title)
    ax.tick_params(axis="x", rotation=0); ax.legend(title=hue, bbox_to_anchor=(1.01, 1), loc="upper left")
    return ct


# ------------------------------------------------------------------ numerical
def n_u1(df):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["age"].dropna(), bins=range(int(df.age.min()), int(df.age.max()) + 3, 2), color=RED, ax=ax)
    ax.axvline(df["age"].median(), color="black", ls="--", lw=1, label=f"Median = {df.age.median():.0f}")
    ax.set(title="N-U1  Histogram: age of respondents", xlabel="Age (years)", ylabel="Number of respondents"); ax.legend()
    return fig, f"n = {len(df)} · median age {df.age.median():.0f} · range {df.age.min():.0f}–{df.age.max():.0f}"


def n_u2(df):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    sns.boxplot(x=df["sleep_hours"], color="#F4A6B2", width=0.45, ax=ax)
    ax.set(title="N-U2  Box plot: usual sleep per night", xlabel="Hours of sleep per night")
    q1, q3 = df.sleep_hours.quantile([.25, .75])
    return fig, f"n = {len(df)} · median {df.sleep_hours.median():g} h · Q1 {q1:g} h · Q3 {q3:g} h · under 5 h: {(df.sleep_hours < 5).sum()}"


def n_b1(df):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    order = [o for o in ["Yes", "No"] if o in set(df.ever_donated)]
    sns.violinplot(data=df, x="ever_donated", y="willingness", hue="ever_donated", legend=False, order=order, hue_order=order,
                   palette=[RED, GREY][:len(order)] if order == ["Yes", "No"] or order == ["Yes"] else [GREY], inner="quart", cut=0, ax=ax)
    counts = df.ever_donated.value_counts()
    ax.set_xticks(range(len(order)), [f"{o}\n(n={counts.get(o, 0)})" for o in order])
    ax.set(title="N-B1  Violin plot: willingness to donate in the next 6 months", xlabel="Have you ever donated blood?",
           ylabel="Willingness (1 = not at all, 10 = very)")
    med = df.groupby("ever_donated")["willingness"].median()
    return fig, " · ".join(f"median willingness ({k}) = {med[k]:g}" for k in order)


def n_b2(df):
    donors = donors_of(df)
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    sns.regplot(data=donors, x="age", y="times_donated", ci=None, color=RED, scatter_kws={"alpha": 0.5, "s": 30},
                line_kws={"color": "black", "lw": 1}, ax=ax)
    r = donors[["age", "times_donated"]].corr().iloc[0, 1]
    ax.set(title=f"N-B2  Scatter plot: age vs times donated (donors, n={len(donors)}, r = {r:.2f})", xlabel="Age (years)", ylabel="Times donated")
    return fig, f"donors n = {len(donors)} · Pearson r = {r:.2f}"


def n_b3(df):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    hue = [g for g in ["Male", "Female"] if g in set(df.gender)]
    sns.kdeplot(data=df, x="weight_kg", hue="gender", hue_order=hue, palette=PAL_G, fill=True, alpha=0.3, common_norm=False, ax=ax)
    for g in hue: ax.axvline(df[df.gender == g].weight_kg.median(), color=PAL_G[g], ls="--", lw=1)
    ax.axvline(45, color=RED, lw=1.2); ax.text(45.5, ax.get_ylim()[1] * 0.92, "45 kg minimum", color=RED, fontsize=9)
    ax.set(title="N-B3  Density plot: body weight by gender (dashed = medians)", xlabel="Weight (kg)", ylabel="Density")
    med = df.groupby("gender")["weight_kg"].median()
    return fig, " · ".join(f"median {g} {med[g]:g} kg" for g in hue) + f" · under 45 kg: {(df.weight_kg < 45).sum()}"


def n_b4(df):
    d = donors_of(df).dropna(subset=["months_since_last"]).copy()
    bands = [0, 4, 9, 14, 19, 24]; labels = ["1–4", "5–9", "10–14", "15–19", "20–24"]
    d["band"] = pd.cut(d["times_donated"], bins=bands, labels=labels)
    g = d.groupby("band", observed=False)["months_since_last"].agg(["mean", "median", "count"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(labels, g["mean"], marker="o", color=RED, lw=2.2, label="Mean")
    ax.plot(labels, g["median"], marker="s", color=GREY, lw=1.6, ls="--", label="Median")
    for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
        if pd.notna(m): ax.text(i, m + 1.2, f"{m:.0f}\n(n={n})", ha="center", fontsize=8.5)
    r = d[["times_donated", "months_since_last"]].corr().iloc[0, 1]
    ax.set(title=f"N-B4  Line chart: months since last donation by times donated (n={len(d)}, r = {r:.2f})",
           xlabel="Times donated (band)", ylabel="Months since last donation", ylim=(0, np.nanmax(g["mean"]) + 10))
    ax.legend()
    return fig, f"donors n = {len(d)} · Pearson r = {r:.2f}"


def n_m1(df):
    donors = donors_of(df)
    hue = [g for g in ["Male", "Female"] if g in set(donors.gender)]
    g = sns.pairplot(donors[["age", "times_donated", "months_since_last", "gender"]], hue="gender", hue_order=hue, palette=PAL_G,
                     plot_kws={"alpha": 0.45, "s": 18}, height=2.3, corner=True)
    g.figure.suptitle(f"N-M1  Pair plot: age, times donated and months since last donation by gender (donors, n={len(donors)})",
                      y=1.02, fontweight="bold")
    return g.figure, f"donors n = {len(donors)}"


def n_m2(df):
    cols = ["age", "weight_kg", "sleep_hours", "meds_days_per_month", "willingness"]
    corr = df[cols].corr()
    labels = ["Age", "Weight", "Sleep", "Medicine days", "Willingness"]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax, xticklabels=labels, yticklabels=labels)
    ax.set_title(f"N-M2  Heatmap: correlations between numerical answers (n={len(df)})")
    off = corr.where(~np.eye(len(cols), dtype=bool)).abs()
    return fig, f"n = {len(df)} · largest |r| = {np.nanmax(off.values):.2f}"


# ------------------------------------------------------------------ categorical
def c_u1(df):
    vc = df["blood_type"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(vc.index, vc.values, color=[GREY if i == "Don't know" else RED for i in vc.index])
    for b, v in zip(bars, vc.values): ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v} ({v / len(df) * 100:.0f}%)", ha="center", fontsize=9)
    ax.set(title=f"C-U1  Bar chart: blood type of respondents (n={len(df)})", xlabel="Blood type", ylabel="Number of respondents")
    return fig, f"most common: {vc.index[0]} ({vc.iloc[0]}, {vc.iloc[0] / len(df) * 100:.0f}%)"


def c_u2(df):
    vc = df["ever_donated"].value_counts().reindex(["Yes", "No"]).fillna(0).astype(int)
    keep = vc[vc > 0]
    names = {"Yes": "Yes, I have", "No": "No, never"}
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(keep.values, labels=[names[k] for k in keep.index], colors=[RED if k == "Yes" else GREY for k in keep.index], startangle=90,
           counterclock=False, autopct=lambda p: f"{p:.0f}%\n({round(p * keep.sum() / 100)})", pctdistance=0.78,
           wedgeprops={"width": 0.42, "edgecolor": "white"}, textprops={"fontsize": 11})
    ax.text(0, 0, f"n = {keep.sum()}", ha="center", va="center", fontsize=13, fontweight="bold")
    ax.set_title("C-U2  Donut chart: have you ever donated blood?")
    return fig, f"Yes {vc['Yes']} ({vc['Yes'] / vc.sum() * 100:.0f}%) · No {vc['No']} ({vc['No'] / vc.sum() * 100:.0f}%)"


def c_b1(df):
    order = [g for g in ["Male", "Female"] if g in set(df.gender)]
    hue = [h for h in ["Yes", "No"] if h in set(df.ever_donated)]
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    sns.countplot(data=df, x="gender", hue="ever_donated", order=order, hue_order=hue, palette=[RED, GREY][:len(hue)] if hue[0] == "Yes" else [GREY], ax=ax)
    for c in ax.containers: ax.bar_label(c, fontsize=9)
    ct = pd.crosstab(df.gender, df.ever_donated).reindex(columns=["Yes", "No"], fill_value=0)
    ax.set_xticks(range(len(order)), [f"{g}\n({ct.loc[g, 'Yes'] / ct.loc[g].sum() * 100:.0f}% donated)" for g in order])
    ax.set(title="C-B1  Grouped bar chart: ever donated blood, by gender", xlabel="", ylabel="Number of respondents"); ax.legend(title="Ever donated?")
    return fig, " · ".join(f"{g}: {ct.loc[g, 'Yes']} of {ct.loc[g].sum()} donated" for g in order)


def c_b2(df):
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ct = stacked100(df, "category", "ever_donated", ax, ["Student", "Civilian", "Police or Army"], ["Yes", "No"], [RED, GREY],
                    "C-B2  100% stacked bar: ever donated blood, by respondent group")
    ax.set_xlabel("Respondent group")
    ct = ct.reindex(columns=["Yes", "No"], fill_value=0)
    return fig, " · ".join(f"{g} {ct.loc[g, 'Yes'] / ct.loc[g].sum() * 100:.0f}% donated" for g in ct.index)


def c_b3(df):
    donors = donors_of(df)
    ct = pd.crosstab(donors.category, donors.last_location).reindex([g for g in ["Police or Army", "Civilian", "Student"] if g in set(donors.category)])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ct.plot(kind="barh", ax=ax, color=[RED, "#F4A6B2"][:ct.shape[1]], width=0.7, edgecolor="white")
    for c in ax.containers: ax.bar_label(c, fontsize=9, padding=2)
    ax.set(title=f"C-B3  Horizontal bar chart: place of last donation, by group (donors, n={ct.values.sum()})", xlabel="Number of donors", ylabel="")
    ax.legend(title="Last donated at", loc="lower right")
    return fig, f"donors n = {ct.values.sum()}"


def c_b4(df):
    order = [o for o in ["O", "A", "B", "AB", "Don't know"] if o in set(df.blood_type)]
    rows = [r for r in ["Yes", "No"] if r in set(df.ever_donated)]
    ct = pd.crosstab(df.ever_donated, df.blood_type).reindex(rows).reindex(columns=order, fill_value=0)
    colors = dict(zip(["O", "A", "B", "AB", "Don't know"], ["#B0122A", "#D6455B", "#E98A98", "#F4C2CA", "#8E8E93"]))
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ct.plot(kind="bar", stacked=True, ax=ax, color=[colors[c] for c in order], edgecolor="white", width=0.6)
    for i, (g, row) in enumerate(ct.iterrows()):
        dk = row.get("Don't know", 0)
        ax.text(i, row.sum() + 8, f"n={row.sum()} · Don't know {dk} ({dk / row.sum() * 100:.0f}%)", ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)), [{"Yes": "Donated before", "No": "Never donated"}[r] for r in rows], rotation=0)
    ax.set(title="C-B4  Stacked bar chart: blood type by donation experience", xlabel="", ylabel="Number of respondents", ylim=(0, ct.sum(axis=1).max() * 1.12))
    ax.legend(title="Blood type", bbox_to_anchor=(1.01, 1), loc="upper left")
    dk = "Don't know"
    return fig, " · ".join(f"{r}: {dk} {ct.loc[r].get(dk, 0)} of {ct.loc[r].sum()}" for r in rows)


def c_m1(df):
    groups = [g for g in ["Student", "Civilian", "Police or Army"] if g in set(df.category)]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups) + 0.5, 4.3), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, g in zip(axes, groups):
        stacked100(df[df.category == g], "gender", "ever_donated", ax, ["Male", "Female"], ["Yes", "No"], [RED, GREY], g)
        ax.set_xlabel("")
        if ax is not axes[-1] and ax.get_legend(): ax.get_legend().remove()
    fig.suptitle("C-M1  Faceted stacked bar chart: ever donated blood, by gender within each respondent group", fontweight="bold")
    return fig, f"{len(groups)} respondent group panel(s)"


def c_m2(df):
    d = donors_of(df).dropna(subset=["last_result", "last_type", "last_location"])
    types = [t for t in ["Whole blood", "Platelets", "Plasma", "Not sure"] if t in set(d.last_type)]
    rate = d.assign(acc=(d.last_result == "Accepted") * 100).groupby(["last_location", "last_type"]).acc.mean().unstack().reindex(columns=types)
    n = d.groupby(["last_location", "last_type"]).size().unstack().reindex(columns=types).fillna(0).astype(int)
    labels = rate.round(0).fillna(-1).astype(int).astype(str).replace("-1", "–") + "%\n(n=" + n.astype(str) + ")"
    fig, ax = plt.subplots(figsize=(8, 3.6))
    sns.heatmap(rate, annot=labels, fmt="", cmap="RdYlGn", vmin=50, vmax=100, linewidths=2, linecolor="white", cbar_kws={"label": "% accepted"}, ax=ax)
    ax.set(title=f"C-M2  Contingency-table heatmap: % of last attempts accepted (donors, n={len(d)})", xlabel="Donation type", ylabel="Place of last donation")
    ax.tick_params(axis="y", rotation=0)
    acc = (d.last_result == "Accepted").mean() * 100
    return fig, f"donors n = {len(d)} · {acc:.0f}% of last attempts accepted"


CHART_FUNCS = {"N-U1": n_u1, "N-U2": n_u2, "N-B1": n_b1, "N-B2": n_b2, "N-B3": n_b3, "N-B4": n_b4, "N-M1": n_m1, "N-M2": n_m2,
               "C-U1": c_u1, "C-U2": c_u2, "C-B1": c_b1, "C-B2": c_b2, "C-B3": c_b3, "C-B4": c_b4, "C-M1": c_m1, "C-M2": c_m2}
# charts that use donor-only answers (need at least a few donors in the filtered data)
NEEDS_DONORS = {"N-B2", "N-B4", "N-M1", "C-B3", "C-M2"}
