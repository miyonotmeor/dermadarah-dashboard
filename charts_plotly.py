"""Interactive (Plotly) versions of the 16 EDA charts: hover for exact values, zoom, pan,
click a legend item to hide/show it, double-click to reset. Same data and colours as the report charts."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

RED, GREY, PINK = "#B0122A", "#8E8E93", "#F4A6B2"
PAL_DON = {"Yes": RED, "No": GREY}
PAL_G = {"Male": "#3A6EA5", "Female": "#D6608B"}
BT_ORDER = ["O", "A", "B", "AB", "Don't know"]
BT_COL = dict(zip(BT_ORDER, ["#B0122A", "#D6455B", "#E98A98", "#F4C2CA", "#8E8E93"]))
CAT_ORDER = ["Student", "Civilian", "Police or Army"]
FONT = dict(family="Source Sans Pro, Arial, sans-serif", size=13, color="#1F1F24")


def _style(fig, title, h=420, legend=True):
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=h, font=FONT, template="plotly_white",
                      margin=dict(l=10, r=10, t=60, b=10), hoverlabel=dict(bgcolor="white", font_size=13),
                      showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
                      bargap=0.25, legend_traceorder="normal",
                      transition=dict(duration=500, easing="cubic-in-out"))   # bars and points glide when filters change
    fig.update_xaxes(showgrid=False, linecolor="#D0D0D5")
    fig.update_yaxes(gridcolor="#EFEFF2", zeroline=False)
    return fig


def donors_of(df):
    return df[df["ever_donated"] == "Yes"]


def _present(order, values):
    s = set(values)
    return [o for o in order if o in s]


# ------------------------------------------------------------------ numerical
def n_u1(df):
    fig = go.Figure(go.Histogram(x=df["age"], xbins=dict(start=int(df.age.min()), size=2), marker_color=RED,
                                 marker_line_color="white", marker_line_width=1,
                                 hovertemplate="Age %{x}<br><b>%{y} respondents</b><extra></extra>"))
    med = df.age.median()
    fig.add_vline(x=med, line_dash="dash", line_color="black", annotation_text=f"Median {med:.0f}", annotation_position="top right")
    fig.update_layout(xaxis_title="Age (years)", yaxis_title="Number of respondents")
    return _style(fig, "N-U1 · Histogram: age of respondents", legend=False)


def n_u2(df):
    fig = go.Figure(go.Box(x=df["sleep_hours"], name="Sleep", marker_color=RED, fillcolor=PINK, line_color=RED,
                           boxpoints="outliers", hoverinfo="x"))
    fig.update_layout(xaxis_title="Hours of sleep per night", yaxis_visible=False)
    return _style(fig, "N-U2 · Box plot: usual sleep per night (hover for median and quartiles)", h=300, legend=False)


def n_b1(df):
    order = _present(["Yes", "No"], df.ever_donated)
    fig = px.violin(df, x="ever_donated", y="willingness", color="ever_donated", category_orders={"ever_donated": order},
                    color_discrete_map=PAL_DON, box=True, points=False)
    fig.update_layout(xaxis_title="Have you ever donated blood?", yaxis_title="Willingness (1 = not at all, 10 = very)")
    return _style(fig, "N-B1 · Violin plot: willingness to donate in the next 6 months", legend=False)


def n_b2(df):
    d = donors_of(df)
    fig = px.scatter(d, x="age", y="times_donated", color_discrete_sequence=[RED], opacity=0.55,
                     hover_data={"gender": True, "category": True, "state": True})
    if len(d) > 2:
        m, c = np.polyfit(d.age, d.times_donated, 1)
        xs = np.array([d.age.min(), d.age.max()])
        fig.add_trace(go.Scatter(x=xs, y=m * xs + c, mode="lines", line=dict(color="black", width=2), name="Trend", hoverinfo="skip"))
    r = d[["age", "times_donated"]].corr().iloc[0, 1] if len(d) > 2 else float("nan")
    fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1)), selector=dict(mode="markers"))
    fig.update_layout(xaxis_title="Age (years)", yaxis_title="Times donated")
    return _style(fig, f"N-B2 · Scatter: age vs times donated (donors, n={len(d)}, r = {r:.2f})", legend=False)


def n_b3(df):
    fig = go.Figure()
    xs = np.linspace(max(25, df.weight_kg.min() - 5), df.weight_kg.max() + 5, 300)
    for g in _present(["Male", "Female"], df.gender):
        w = df[df.gender == g].weight_kg.dropna()
        if len(w) > 2 and w.std() > 0:
            fig.add_trace(go.Scatter(x=xs, y=gaussian_kde(w)(xs), mode="lines", fill="tozeroy", name=f"{g} (median {w.median():g} kg)",
                                     line=dict(color=PAL_G[g], width=2), opacity=0.6,
                                     hovertemplate=f"{g}<br>Weight %{{x:.0f}} kg<br>Density %{{y:.4f}}<extra></extra>"))
            fig.add_vline(x=w.median(), line_dash="dash", line_color=PAL_G[g])
    fig.add_vline(x=45, line_color=RED, annotation_text="45 kg minimum", annotation_font_color=RED)
    fig.update_layout(xaxis_title="Weight (kg)", yaxis_title="Density")
    return _style(fig, f"N-B3 · Density: body weight by gender (under 45 kg: {(df.weight_kg < 45).sum()})")


def n_b4(df):
    d = donors_of(df).dropna(subset=["months_since_last"]).copy()
    labels = ["1–4", "5–9", "10–14", "15–19", "20–24"]
    d["band"] = pd.cut(d["times_donated"], bins=[0, 4, 9, 14, 19, 24], labels=labels)
    g = d.groupby("band", observed=False)["months_since_last"].agg(["mean", "median", "count"]).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.band, y=g["mean"], mode="lines+markers+text", name="Mean", line=dict(color=RED, width=2),
                             marker=dict(size=9), text=[f"{v:.0f}" if pd.notna(v) else "" for v in g["mean"]], textposition="top center",
                             customdata=g["count"], hovertemplate="Times donated %{x}<br><b>Mean %{y:.1f} months</b><br>n = %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=g.band, y=g["median"], mode="lines+markers", name="Median", line=dict(color=GREY, width=2, dash="dash"),
                             marker=dict(size=8, symbol="square"), hovertemplate="Median %{y:.0f} months<extra></extra>"))
    r = d[["times_donated", "months_since_last"]].corr().iloc[0, 1] if len(d) > 2 else float("nan")
    fig.update_layout(xaxis_title="Times donated (band)", yaxis_title="Months since last donation", hovermode="x unified")
    return _style(fig, f"N-B4 · Line: months since last donation by times donated (n={len(d)}, r = {r:.2f})")


def n_m1(df):
    d = donors_of(df)
    fig = px.scatter_matrix(d, dimensions=["age", "times_donated", "months_since_last"], color="gender",
                            color_discrete_map=PAL_G, opacity=0.5,
                            labels={"age": "Age", "times_donated": "Times donated", "months_since_last": "Months since last"})
    fig.update_traces(diagonal_visible=False, showupperhalf=False, marker=dict(size=5))
    return _style(fig, f"N-M1 · Pair plot by gender (donors, n={len(d)}) · drag to select points in one panel", h=560)


def n_m2(df):
    cols = ["age", "weight_kg", "sleep_hours", "meds_days_per_month", "willingness"]
    names = ["Age", "Weight", "Sleep", "Medicine days", "Willingness"]
    corr = df[cols].corr().round(2)
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, colorscale="RdBu_r", zmin=-1, zmax=1, text=corr.values,
                               texttemplate="%{text:.2f}", hovertemplate="%{y} × %{x}<br><b>r = %{z:.2f}</b><extra></extra>",
                               xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, f"N-M2 · Correlation heatmap (n={len(df)})", h=440, legend=False)


# ------------------------------------------------------------------ categorical
def c_u1(df):
    vc = df["blood_type"].value_counts().reset_index()
    vc.columns = ["blood_type", "n"]
    vc["pct"] = vc.n / vc.n.sum() * 100
    fig = px.bar(vc, x="blood_type", y="n", color="blood_type", color_discrete_map={**{b: RED for b in BT_ORDER}, "Don't know": GREY},
                 text=[f"{n} ({p:.0f}%)" for n, p in zip(vc.n, vc.pct)], custom_data=["pct"])
    fig.update_traces(textposition="outside", cliponaxis=False,
                      hovertemplate="Blood type %{x}<br><b>%{y} respondents</b> (%{customdata[0]:.1f}%)<extra></extra>")
    fig.update_layout(xaxis_title="Blood type", yaxis_title="Number of respondents")
    return _style(fig, f"C-U1 · Bar chart: blood type of respondents (n={len(df)})", legend=False)


def c_u2(df):
    vc = df["ever_donated"].value_counts().reindex(["Yes", "No"]).dropna()
    fig = go.Figure(go.Pie(labels=["Yes, I have" if k == "Yes" else "No, never" for k in vc.index], values=vc.values, hole=0.55,
                           marker=dict(colors=[PAL_DON[k] for k in vc.index], line=dict(color="white", width=2)),
                           sort=False, direction="clockwise", textinfo="percent+value",
                           hovertemplate="%{label}<br><b>%{value} respondents</b> (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>n = {int(vc.sum())}</b>", showarrow=False, font=dict(size=16))
    return _style(fig, "C-U2 · Donut: have you ever donated blood?", h=400)


def c_b1(df):
    ct = pd.crosstab(df.gender, df.ever_donated).reindex(index=_present(["Male", "Female"], df.gender),
                                                          columns=["Yes", "No"], fill_value=0)
    fig = go.Figure()
    for k in ["Yes", "No"]:
        pct = ct[k] / ct.sum(axis=1) * 100
        fig.add_trace(go.Bar(x=ct.index, y=ct[k], name="Donated" if k == "Yes" else "Never donated", marker_color=PAL_DON[k],
                             text=ct[k], textposition="outside", customdata=pct,
                             hovertemplate="%{x} · " + k + "<br><b>%{y} people</b> (%{customdata:.0f}% of this gender)<extra></extra>"))
    fig.update_layout(barmode="group", xaxis_title="", yaxis_title="Number of respondents")
    return _style(fig, "C-B1 · Grouped bar: ever donated, by gender")


def _stacked100(data, x, x_order, title):
    ct = pd.crosstab(data[x], data.ever_donated).reindex(index=_present(x_order, data[x]), columns=["Yes", "No"], fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for k in ["Yes", "No"]:
        fig.add_trace(go.Bar(x=ct.index, y=pct[k], name="Donated" if k == "Yes" else "Never donated", marker_color=PAL_DON[k],
                             marker_line_color="white", marker_line_width=2, text=[f"{v:.0f}%" for v in pct[k]],
                             textposition="inside", insidetextfont=dict(color="white"), customdata=ct[k],
                             hovertemplate="%{x}<br><b>%{y:.1f}%</b> " + ("donated" if k == "Yes" else "never donated") +
                                           " (%{customdata} people)<extra></extra>"))
    for g in ct.index:
        fig.add_annotation(x=g, y=104, text=f"n={ct.loc[g].sum()}", showarrow=False, font=dict(size=11))
    fig.update_layout(barmode="stack", yaxis=dict(range=[0, 110], title="Percentage within group (%)"))
    return _style(fig, title)


def c_b2(df):
    fig = _stacked100(df, "category", CAT_ORDER, "C-B2 · 100% stacked bar: ever donated, by respondent group")
    fig.update_layout(xaxis_title="Respondent group")
    return fig


def c_b3(df):
    d = donors_of(df)
    ct = pd.crosstab(d.category, d.last_location).reindex(_present(["Police or Army", "Civilian", "Student"], d.category))
    fig = go.Figure()
    for loc, col in zip(ct.columns, [RED, PINK]):
        fig.add_trace(go.Bar(y=ct.index, x=ct[loc], name=loc, orientation="h", marker_color=col, text=ct[loc], textposition="outside",
                             hovertemplate="%{y}<br>" + loc + ": <b>%{x} donors</b><extra></extra>"))
    fig.update_layout(barmode="group", xaxis_title="Number of donors", yaxis_title="")
    return _style(fig, f"C-B3 · Horizontal bar: place of last donation, by group (donors, n={len(d)})")


def c_b4(df):
    rows = _present(["Yes", "No"], df.ever_donated)
    ct = pd.crosstab(df.ever_donated, df.blood_type).reindex(index=rows, columns=BT_ORDER, fill_value=0)
    names = {"Yes": "Donated before", "No": "Never donated"}
    fig = go.Figure()
    for b in BT_ORDER:
        pct = ct[b] / ct.sum(axis=1) * 100
        fig.add_trace(go.Bar(x=[names[r] for r in rows], y=ct[b], name=b, marker_color=BT_COL[b], marker_line_color="white",
                             marker_line_width=2, customdata=pct,
                             hovertemplate="%{x} · type " + b + "<br><b>%{y} people</b> (%{customdata:.0f}%)<extra></extra>"))
    for r in rows:
        dk = ct.loc[r, "Don't know"]
        fig.add_annotation(x=names[r], y=ct.loc[r].sum(), yshift=14, showarrow=False, font=dict(size=11),
                           text=f"n={ct.loc[r].sum()} · Don't know {dk} ({dk / ct.loc[r].sum() * 100:.0f}%)")
    fig.update_layout(barmode="stack", yaxis_title="Number of respondents", legend_title="Blood type")
    return _style(fig, "C-B4 · Stacked bar: blood type by donation experience")


def c_m1(df):
    groups = _present(CAT_ORDER, df.category)
    fig = make_subplots(rows=1, cols=len(groups), subplot_titles=groups, shared_yaxes=True)
    for i, g in enumerate(groups, 1):
        sub = df[df.category == g]
        ct = pd.crosstab(sub.gender, sub.ever_donated).reindex(index=_present(["Male", "Female"], sub.gender),
                                                                columns=["Yes", "No"], fill_value=0)
        pct = ct.div(ct.sum(axis=1), axis=0) * 100
        for k in ["Yes", "No"]:
            fig.add_trace(go.Bar(x=ct.index, y=pct[k], marker_color=PAL_DON[k], name="Donated" if k == "Yes" else "Never donated",
                                 showlegend=(i == 1), legendgroup=k, text=[f"{v:.0f}%" for v in pct[k]], textposition="inside",
                                 insidetextfont=dict(color="white"), marker_line_color="white", marker_line_width=2, customdata=ct[k],
                                 hovertemplate=g + " · %{x}<br><b>%{y:.1f}%</b> (%{customdata} people)<extra></extra>"),
                          row=1, col=i)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(range=[0, 100], title_text="Percentage (%)", row=1, col=1)
    return _style(fig, "C-M1 · Faceted stacked bar: ever donated, by gender within each group (click legend to hide)", h=440)


def c_m2(df):
    d = donors_of(df).dropna(subset=["last_result", "last_type", "last_location"])
    types = _present(["Whole blood", "Platelets", "Plasma", "Not sure"], d.last_type)
    rate = (d.assign(acc=(d.last_result == "Accepted") * 100).groupby(["last_location", "last_type"]).acc.mean()
            .unstack().reindex(columns=types))
    n = d.groupby(["last_location", "last_type"]).size().unstack().reindex(columns=types).fillna(0).astype(int)
    text = [[(f"{rate.iloc[i, j]:.0f}%<br>(n={n.iloc[i, j]})" if pd.notna(rate.iloc[i, j]) else "–") for j in range(len(types))]
            for i in range(len(rate))]
    fig = go.Figure(go.Heatmap(z=rate.values, x=types, y=list(rate.index), colorscale="RdYlGn", zmin=50, zmax=100, text=text,
                               texttemplate="%{text}", customdata=n.values, xgap=3, ygap=3, colorbar=dict(title="% accepted"),
                               hovertemplate="%{y} · %{x}<br><b>%{z:.0f}% accepted</b><br>n = %{customdata}<extra></extra>"))
    fig.update_layout(xaxis_title="Donation type", yaxis_title="Place of last donation")
    return _style(fig, f"C-M2 · Heatmap: % of last attempts accepted (donors, n={len(d)})", h=360, legend=False)


PLOTLY_FUNCS = {"N-U1": n_u1, "N-U2": n_u2, "N-B1": n_b1, "N-B2": n_b2, "N-B3": n_b3, "N-B4": n_b4, "N-M1": n_m1, "N-M2": n_m2,
                "C-U1": c_u1, "C-U2": c_u2, "C-B1": c_b1, "C-B2": c_b2, "C-B3": c_b3, "C-B4": c_b4, "C-M1": c_m1, "C-M2": c_m2}
