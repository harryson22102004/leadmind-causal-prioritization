"""LeadMind decision-support dashboard using synthetic randomized leads."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split
from leadmind.synthetic import generate_leads
from leadmind.uplift import TLearnerUplift, uplift_at_k, cumulative_gain_curve, qini_area
from leadmind.policy import evaluate_top_k_policy

st.set_page_config(page_title="LeadMind", layout="wide")
st.title("LeadMind")
st.caption("Synthetic causal lead prioritization. Not real Meta or customer data.")
with st.sidebar:
    n = st.slider("Synthetic leads", 3000, 30000, 12000, 1000)
    budget = st.slider("Outreach capacity (% of leads)", 5, 50, 20, 5) / 100
    seed = st.number_input("Random seed", 0, 100000, 42)
data = generate_leads(int(n), int(seed))
features = ["activity_score", "platform_fit_score", "company_size", "tenure_months"]
train, test = train_test_split(data, test_size=0.30, random_state=int(seed), stratify=data.treatment)
model = TLearnerUplift(random_state=int(seed)).fit(train, features)
scores = model.predict_uplift(test)
test = test.copy()
test["predicted_uplift"] = scores
test["propensity_baseline"] = model.control_model.predict_proba(test[features])[:, 1]
ranking = test.sort_values("predicted_uplift", ascending=False)
policy = evaluate_top_k_policy(test, scores, budget, treatment_probability=0.5)
top_uplift = uplift_at_k(test.converted, test.treatment, scores, budget)
curve = cumulative_gain_curve(test.converted, test.treatment, scores)
a, b, c, d = st.columns(4)
a.metric("Training leads", f"{len(train):,}")
b.metric("Holdout leads", f"{len(test):,}")
c.metric("Top-K uplift estimate", f"{top_uplift['uplift']:.3f}" if np.isfinite(top_uplift["uplift"]) else "n/a")
d.metric("Qini-style area", f"{qini_area(curve):.4f}")
st.subheader("Cumulative incremental gain")
st.plotly_chart(px.line(curve, x="fraction_targeted", y="incremental_gain",
                        labels={"fraction_targeted": "Share of leads targeted", "incremental_gain": "Cumulative incremental gain"}),
                use_container_width=True)
st.subheader("Budget-constrained policy comparison")
st.json(policy)
st.caption("Policy values are inverse-propensity estimates on a randomized synthetic holdout sample. They can be noisy.")
st.subheader("Lead ranking preview")
display_cols = ["lead_id", "segment", "region", "activity_score", "platform_fit_score",
                "predicted_uplift", "propensity_baseline"]
st.dataframe(ranking[display_cols].head(30), use_container_width=True)
st.subheader("Segment diagnostics")
segment_table = (test.assign(predicted_uplift=scores)
                 .groupby("segment").agg(leads=("lead_id", "count"),
                   mean_predicted_uplift=("predicted_uplift", "mean"),
                   observed_conversion=("converted", "mean")).reset_index())
st.dataframe(segment_table, use_container_width=True)
st.download_button("Download holdout lead scores", ranking.to_csv(index=False),
                   "leadmind_holdout_scores.csv", "text/csv")
st.warning("Do not auto-contact leads based on this demo. Validate the policy prospectively, assess uncertainty and fairness, and keep a human decision-maker in the loop.")
