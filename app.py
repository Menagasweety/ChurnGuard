import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="ChurnGuard | Customer Intelligence", page_icon="CG", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    :root { --ink:#172b4d; --muted:#66758a; --teal:#087e8b; --teal-dark:#06616b;
            --orange:#f28c45; --paper:#f5f8fb; --line:#e5ebf1; --purple:#7662d5; --blue:#3b82c4; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:var(--paper); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(245,248,251,.88); }
    .block-container { max-width:1440px; padding-top:2rem; padding-bottom:3rem; }
    h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--ink); letter-spacing:-.035em; }
    h1 { font-size:2.25rem !important; }
    [data-testid="stMetric"] { background:#fff; padding:1.15rem 1.3rem; border:1px solid var(--line);
       border-radius:16px; box-shadow:0 5px 18px rgba(23,43,77,.045); }
    [data-testid="stMetricLabel"] { color:var(--muted); font-weight:600; }
    [data-testid="stMetricValue"] { color:var(--ink); font-family:'Manrope',sans-serif; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
    [data-testid="stTabs"] button[role="tab"] { border-radius:10px 10px 0 0; padding:12px 18px; color:var(--muted); font-weight:600; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:var(--teal-dark); border-bottom:3px solid var(--teal); }
    [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] div[data-testid="stAlert"] { border-radius:12px; }
    div.stButton > button[kind="primary"] { background:var(--teal); border:0; border-radius:10px; font-weight:700; padding:.65rem 1.1rem; }
    div.stButton > button[kind="primary"]:hover { background:var(--teal-dark); border:0; }
    [data-testid="stSelectbox"], [data-testid="stNumberInput"], [data-testid="stSlider"] { margin-bottom:.25rem; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .brandline { display:flex; align-items:center; gap:12px; margin-bottom:1.6rem; }
    .brandmark { width:42px; height:42px; border-radius:13px; display:flex; align-items:center; justify-content:center;
       color:#fff; background:linear-gradient(135deg,#087e8b,#14a3a0); font-size:21px; box-shadow:0 5px 12px #087e8b33; }
    .brandname { color:var(--ink); font:800 17px 'Manrope',sans-serif; }
    .brandtag { color:var(--muted); font-size:12px; margin-top:1px; }
    .eyebrow { color:var(--teal); text-transform:uppercase; font-weight:700; letter-spacing:.12em; font-size:11px; margin-bottom:5px; }
    .section-note { color:var(--muted); margin-top:-.65rem; margin-bottom:1.2rem; }
    .risk-note { background:#fff; border-left:4px solid var(--orange); border-radius:8px; padding:12px 15px; color:var(--muted); }
    .hero-title { animation:rise-in .7s ease-out both; background:linear-gradient(95deg,#172b4d 5%,#087e8b 58%,#7662d5 100%);
       -webkit-background-clip:text; background-clip:text; color:transparent; font:800 clamp(30px,4vw,48px)/1.12 'Manrope',sans-serif;
       letter-spacing:-.045em; max-width:850px; margin:.1rem 0 .8rem; }
    .model-hero { position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between; gap:24px;
       padding:25px 30px; margin:18px 0 20px; border-radius:22px; color:#fff;
       background:linear-gradient(115deg,#123a59 0%,#087e8b 52%,#7662d5 100%);
       box-shadow:0 14px 36px rgba(8,126,139,.20); animation:rise-in .8s ease-out both; }
    .model-hero:after { content:''; position:absolute; width:300px; height:300px; right:18%; top:-220px; border:1px solid #ffffff33;
       border-radius:50%; box-shadow:0 0 0 28px #ffffff0d,0 0 0 58px #ffffff0a; animation:orbit 14s linear infinite; }
    .model-kicker { font-size:11px; text-transform:uppercase; letter-spacing:.16em; font-weight:700; color:#d5fbf5; }
    .model-name { font:800 clamp(24px,3vw,36px)/1.2 'Manrope',sans-serif; margin:5px 0; }
    .model-copy { color:#e0f4f5; font-size:14px; }
    .score-badge { position:relative; z-index:1; min-width:150px; padding:12px 18px; border-radius:16px;
       background:#ffffff1d; border:1px solid #ffffff48; text-align:center; backdrop-filter:blur(5px); }
    .score-value { font:800 34px 'Manrope',sans-serif; }
    .score-label { color:#e0f4f5; font-size:12px; }
    .reason-card { height:100%; min-height:126px; padding:17px 18px; border:1px solid var(--line); border-radius:16px;
       background:#fff; box-shadow:0 5px 18px rgba(23,43,77,.04); animation:rise-in .65s ease-out both; }
    .reason-card:nth-child(2) { animation-delay:.08s; } .reason-card:nth-child(3) { animation-delay:.16s; }
    .reason-icon { font-size:20px; margin-bottom:8px; }
    .reason-title { color:var(--ink); font-weight:700; margin-bottom:5px; }
    .reason-copy { color:var(--muted); font-size:13px; line-height:1.5; }
    @keyframes rise-in { from { opacity:0; transform:translateY(13px); } to { opacity:1; transform:translateY(0); } }
    @keyframes orbit { to { transform:rotate(360deg); } }
    @media (prefers-reduced-motion: reduce) { *,*::before,*::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; } }
    @media (max-width:640px) { .model-hero { align-items:flex-start; flex-direction:column; padding:21px; } .score-badge { text-align:left; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("data/telco_clean.csv")


@st.cache_data
def load_metrics():
    with open("reports/metrics.json", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def build_risk_hints(data):
    """Find the highest observed churn segment for each input feature."""
    overall_rate = data["Churn"].eq("Yes").mean()
    hints = []
    numeric_features = {"tenure", "MonthlyCharges", "TotalCharges"}

    for feature in data.columns.drop("Churn"):
        work = data[[feature, "Churn"]].dropna().copy()
        if feature in numeric_features:
            work["segment"] = pd.qcut(work[feature], q=4, duplicates="drop")
            groups = work.groupby("segment", observed=True)["Churn"].agg(
                rate=lambda values: values.eq("Yes").mean(), customers="size"
            )
            segment = groups["rate"].idxmax()
            lower, upper = segment.left, segment.right
            suffix = " months" if feature == "tenure" else ""
            display_value = f"{lower:,.0f} to {upper:,.0f}{suffix}"
        else:
            groups = work.groupby(feature, observed=True)["Churn"].agg(
                rate=lambda values: values.eq("Yes").mean(), customers="size"
            )
            segment = groups["rate"].idxmax()
            display_value = str(segment)

        rate = float(groups.loc[segment, "rate"])
        count = int(groups.loc[segment, "customers"])
        hints.append({
            "Feature": feature,
            "Higher-churn value / range": display_value,
            "Observed churn rate": rate,
            "Customers in segment": count,
            "Above dataset average": rate - overall_rate,
        })

    return pd.DataFrame(hints).sort_values("Observed churn rate", ascending=False), overall_rate


b = load_bundle()
model, thr = b["model"], b["threshold"]
df, metrics = load_data(), load_metrics()
X = df.drop(columns="Churn")

st.markdown(
    '<div class="brandline"><div class="brandmark">CG</div><div><div class="brandname">CHURNGUARD</div>'
    '<div class="brandtag">Customer intelligence workspace</div></div></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="eyebrow">RETENTION ANALYTICS / OVERVIEW</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">See churn risk sooner.<br>Keep customer value growing.</div>', unsafe_allow_html=True)
st.markdown('<p class="section-note">Explore customer behavior, assess individual risk, and prioritize retention outreach.</p>', unsafe_allow_html=True)

best_name = metrics["best"]
best_score = metrics["results"][best_name]["final_cv"]
st.markdown(
    f'<div class="model-hero"><div><div class="model-kicker">Top model / selected by cross-validation</div>'
    f'<div class="model-name">{best_name}</div><div class="model-copy">Highest final cross-validation accuracy across the evaluated models.</div></div>'
    f'<div class="score-badge"><div class="score-value">{best_score:.1%}</div><div class="score-label">Best CV accuracy</div></div></div>',
    unsafe_allow_html=True,
)

reason_cols = st.columns(3)
reasons = [
    ("01", "How we chose", "Compared Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting with stratified cross-validation."),
    ("02", "Why this model", f"{best_name} led with {best_score:.1%} final CV accuracy. The held-out test accuracy is {metrics['results'][best_name]['test']['accuracy']:.1%}."),
    ("03", "A fair check", "The test set was kept separate from model selection, so it provides an independent check on performance."),
]
for col, (icon, title, copy) in zip(reason_cols, reasons):
    col.markdown(f'<div class="reason-card"><div class="reason-icon">{icon}</div><div class="reason-title">{title}</div><div class="reason-copy">{copy}</div></div>', unsafe_allow_html=True)

ranked = sorted(((name, values["final_cv"]) for name, values in metrics["results"].items() if "final_cv" in values), key=lambda item: item[1], reverse=True)
rank_df = pd.DataFrame(ranked, columns=["Model", "Cross-validation accuracy"])
rank_fig = px.bar(rank_df, x="Cross-validation accuracy", y="Model", orientation="h", text="Cross-validation accuracy",
                  color="Cross-validation accuracy", color_continuous_scale=["#53c6bb", "#087e8b", "#7662d5"])
rank_fig.update_traces(texttemplate="%{x:.1%}", textposition="outside", marker_line_width=0)
rank_fig.update_layout(template="plotly_white", height=240, showlegend=False, coloraxis_showscale=False,
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       margin=dict(l=10,r=60,t=15,b=15), xaxis=dict(range=[0,1], tickformat=".0%", title="CV accuracy"),
                       yaxis=dict(autorange="reversed", title=""), font=dict(family="DM Sans", color="#172b4d"))
st.markdown("**Model ranking**  |  final cross-validation accuracy, highest first")
st.plotly_chart(rank_fig, use_container_width=True)

summary = st.columns(4)
summary[0].metric("Customers analyzed", f"{len(df):,}")
summary[1].metric("Churn rate", f"{df.Churn.eq('Yes').mean():.1%}")
summary[2].metric("Held-out accuracy", f"{metrics['results'][best_name]['test']['accuracy']:.1%}")
summary[3].metric("Risk threshold", f"{thr:.0%}")

t1, t2, t3, t4 = st.tabs(["Risk assessment", "Customer insights", "Model performance", "Batch scoring"])

with t1:
    st.subheader("Assess a customer")
    st.markdown('<p class="section-note">Enter account details to estimate churn probability and guide a retention action.</p>', unsafe_allow_html=True)
    risk_hints, overall_churn_rate = build_risk_hints(df)
    with st.expander("High-risk hints: which values tend to churn more?", expanded=True):
        st.markdown(
            f"The dataset average churn rate is **{overall_churn_rate:.1%}**. These are the highest-churn "
            "single-feature segments in this dataset, sorted from highest rate to lowest. They are clues, "
            "not hard rules: the prediction combines all entered values together."
        )
        display_hints = risk_hints.copy()
        display_hints["Observed churn rate"] = display_hints["Observed churn rate"].map(lambda rate: f"{rate:.1%}")
        display_hints["Above dataset average"] = display_hints["Above dataset average"].map(lambda rate: f"{rate:+.1%}")
        st.dataframe(display_hints, hide_index=True, use_container_width=True)
        st.caption("Example: 42% means about 42 out of 100 customers in that segment churned in this dataset. It does not guarantee this customer's outcome.")
    cols, row = st.columns(4), {}
    for i, col in enumerate(X.columns.drop("TotalCharges")):
        w = cols[i % 4]
        if col == "tenure":
            row[col] = w.slider("Tenure (months)", 0, 72, 12)
        elif col == "MonthlyCharges":
            row[col] = w.number_input("Monthly charges", 18.0, 120.0, 70.0)
        else:
            row[col] = w.selectbox(col, sorted(X[col].unique()))
    row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
    st.caption("Total charges are estimated from tenure × monthly charges.")
    if st.button("Calculate churn risk", type="primary"):
        probability = model.predict_proba(pd.DataFrame([row])[X.columns])[0, 1]
        st.progress(float(probability), text=f"Estimated churn probability: {probability:.1%}")
        if probability >= thr:
            st.error("High risk · Prioritize this customer for a retention offer.")
        else:
            st.success("Lower risk · This customer is below the current intervention threshold.")
        st.markdown('<div class="risk-note">Use this score alongside customer context when selecting an outreach strategy.</div>', unsafe_allow_html=True)

with t2:
    st.subheader("Explore customer behavior")
    st.markdown('<p class="section-note">Compare churn patterns across account and service attributes.</p>', unsafe_allow_html=True)
    feature = st.selectbox("Choose a feature", X.columns, index=list(X.columns).index("Contract"))
    chart_col1, chart_col2 = st.columns(2)
    base_layout = dict(template="plotly_white", font=dict(family="DM Sans", color="#172b4d"),
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       margin=dict(l=20, r=20, t=35, b=20), legend_title_text="")
    with chart_col1:
        st.markdown("**Customer distribution**")
        fig = px.histogram(df, x=feature, color="Churn", barmode="group",
                           color_discrete_map={"No": "#087e8b", "Yes": "#f28c45"})
        fig.update_layout(**base_layout)
        st.plotly_chart(fig, use_container_width=True)
    rate = df.Churn.eq("Yes").groupby(df[feature]).mean().reset_index(name="churn_rate")
    with chart_col2:
        st.markdown("**Churn rate by segment**")
        if X[feature].nunique() > 10:
            fig = px.line(rate, x=feature, y="churn_rate", markers=True, color_discrete_sequence=["#087e8b"])
        else:
            fig = px.bar(rate, x=feature, y="churn_rate", color="churn_rate", color_continuous_scale=["#a7d9d6", "#087e8b"])
        fig.update_layout(**base_layout, yaxis_tickformat=".0%", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with st.expander("View descriptive statistics"):
        st.dataframe(df.describe(), use_container_width=True)
    for f in ["eda_2_numeric", "eda_3_categorical", "eda_4_correlation"]:
        st.image(f"reports/{f}.png", use_container_width=True)

with t3:
    st.subheader("Model performance")
    st.markdown(f'<p class="section-note">Selected model: <b>{metrics["best"]}</b> | evaluated on held-out customer records.</p>', unsafe_allow_html=True)
    perf = st.columns(3)
    perf[0].metric("Test accuracy", f"{metrics['test']['accuracy']:.1%}")
    perf[1].metric("Test precision", f"{metrics['test']['precision']:.1%}")
    perf[2].metric("Test recall", f"{metrics['test']['recall']:.1%}")
    model_table = pd.DataFrame({n: {k: r[k] for k in ["baseline_cv", "dedicated_cv", "final_cv"] if k in r} | r.get("test", {}) for n, r in metrics["results"].items()}).T
    model_table = model_table.sort_values("final_cv", ascending=False)
    st.dataframe(model_table, use_container_width=True)
    st.caption("CV columns show cross-validation accuracy. Test metrics use a 0.50 probability threshold.")
    for f in ["eval_confusion", "eval_pr", "eval_importance"]:
        st.image(f"reports/{f}.png", width=700)

with t4:
    st.subheader("Score a customer list")
    st.markdown('<p class="section-note">Upload a CSV containing the same feature columns as the training data to rank customers by risk.</p>', unsafe_allow_html=True)
    up = st.file_uploader("Choose a CSV file", type="csv")
    if up:
        new = pd.read_csv(up)
        missing = set(X.columns) - set(new.columns)
        if missing:
            st.error(f"Missing columns: {', '.join(sorted(missing))}")
        else:
            new["churn_probability"] = model.predict_proba(new[X.columns])[:, 1]
            new = new.sort_values("churn_probability", ascending=False)
            st.dataframe(new, use_container_width=True)
            st.download_button("Download scored customers", new.to_csv(index=False), "churn_scores.csv")
