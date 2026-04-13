import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import shap

st.set_page_config(page_title="NaijaSalary AI", layout="centered")


# ── Data ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_and_train():
    data = {
        "job_title": [
            "Software Engineer","Software Engineer","Software Engineer","Software Engineer","Software Engineer",
            "Data Scientist","Data Scientist","Data Scientist","Data Scientist","Data Scientist",
            "Product Manager","Product Manager","Product Manager","Product Manager","Product Manager",
            "Data Analyst","Data Analyst","Data Analyst","Data Analyst","Data Analyst",
            "DevOps Engineer","DevOps Engineer","DevOps Engineer","DevOps Engineer",
            "UI/UX Designer","UI/UX Designer","UI/UX Designer","UI/UX Designer",
            "Backend Engineer","Backend Engineer","Backend Engineer","Backend Engineer",
            "Frontend Engineer","Frontend Engineer","Frontend Engineer","Frontend Engineer",
            "Cybersecurity Analyst","Cybersecurity Analyst","Cybersecurity Analyst",
            "Machine Learning Engineer","Machine Learning Engineer","Machine Learning Engineer",
            "Business Analyst","Business Analyst","Business Analyst","Business Analyst",
            "Mobile Developer","Mobile Developer","Mobile Developer","Mobile Developer",
        ],
        "industry": [
            "Fintech","Fintech","Fintech","E-commerce","Telecoms",
            "Fintech","Fintech","Healthcare","E-commerce","Telecoms",
            "Fintech","Fintech","E-commerce","Healthcare","Telecoms",
            "Fintech","Banking","E-commerce","Healthcare","Telecoms",
            "Fintech","E-commerce","Telecoms","Banking",
            "Fintech","E-commerce","Telecoms","Banking",
            "Fintech","Fintech","E-commerce","Telecoms",
            "Fintech","E-commerce","Telecoms","Banking",
            "Banking","Fintech","Telecoms",
            "Fintech","Fintech","E-commerce",
            "Banking","Fintech","E-commerce","Healthcare",
            "Fintech","E-commerce","Telecoms","Banking",
        ],
        "experience_years": [
            1,3,5,7,10,
            2,4,6,8,10,
            3,5,7,9,12,
            1,3,5,7,9,
            2,5,7,10,
            1,3,6,8,
            2,4,6,9,
            1,3,5,8,
            3,5,8,
            3,6,9,
            2,4,6,8,
            1,3,5,8,
        ],
        "location": [
            "Lagos","Lagos","Lagos","Abuja","Lagos",
            "Lagos","Abuja","Lagos","Lagos","Abuja",
            "Lagos","Lagos","Abuja","Lagos","Abuja",
            "Lagos","Abuja","Lagos","Lagos","Abuja",
            "Lagos","Lagos","Abuja","Lagos",
            "Lagos","Abuja","Lagos","Lagos",
            "Lagos","Lagos","Abuja","Lagos",
            "Lagos","Abuja","Lagos","Lagos",
            "Lagos","Abuja","Lagos",
            "Lagos","Lagos","Abuja",
            "Lagos","Abuja","Lagos","Lagos",
            "Lagos","Abuja","Lagos","Lagos",
        ],
        "education": [
            "BSc","MSc","BSc","MSc","BSc",
            "MSc","BSc","MSc","BSc","MSc",
            "MBA","MSc","MBA","BSc","MBA",
            "BSc","BSc","MSc","BSc","BSc",
            "BSc","MSc","BSc","BSc",
            "BSc","MSc","BSc","BSc",
            "BSc","MSc","BSc","BSc",
            "BSc","BSc","MSc","BSc",
            "BSc","MSc","BSc",
            "MSc","BSc","MSc",
            "BSc","MBA","BSc","BSc",
            "BSc","BSc","MSc","BSc",
        ],
        "company_size": [
            "Large","Large","Large","Medium","Large",
            "Large","Large","Medium","Large","Large",
            "Large","Large","Medium","Medium","Large",
            "Medium","Large","Medium","Small","Large",
            "Large","Medium","Large","Large",
            "Medium","Small","Large","Large",
            "Large","Large","Medium","Large",
            "Large","Medium","Large","Large",
            "Large","Large","Large",
            "Large","Large","Medium",
            "Large","Large","Medium","Small",
            "Large","Medium","Large","Large",
        ],
        "salary_monthly_ngn": [
            350000,550000,850000,1200000,1800000,
            400000,700000,1100000,1500000,2000000,
            600000,900000,1400000,1800000,2500000,
            250000,450000,700000,1000000,1400000,
            500000,900000,1300000,1900000,
            200000,400000,700000,1000000,
            380000,600000,950000,1400000,
            300000,500000,800000,1200000,
            550000,900000,1500000,
            600000,1100000,1700000,
            350000,600000,900000,1200000,
            280000,480000,750000,1150000,
        ],
    }

    df = pd.DataFrame(data)

    # Encode categoricals
    le_dict = {}
    for col in ["job_title", "industry", "location", "education", "company_size"]:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        le_dict[col] = le

    features = ["job_title_enc","industry_enc","experience_years","location_enc","education_enc","company_size_enc"]
    X = df[features]
    y = df["salary_monthly_ngn"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "r2":   r2_score(y_test, y_pred),
        "mae":  mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
    }

    return model, df, le_dict, features, metrics


model, df, le_dict, features, metrics = load_and_train()


# ── Helpers ───────────────────────────────────────────────────────────────────
def format_naira(amount):
    return "N{:,.0f}".format(amount)


# ── Header ────────────────────────────────────────────────────────────────────
st.title("NaijaSalary AI")
st.caption("Nigerian Salary Estimator - Random Forest + SHAP")
st.markdown("Estimate your market salary based on your role, experience, and location in Nigeria.")
st.divider()

# ── Model Metrics ─────────────────────────────────────────────────────────────
st.subheader("Model Performance")
c1, c2, c3 = st.columns(3)
c1.metric("R2 Score", f"{metrics['r2']:.4f}")
c2.metric("MAE", format_naira(metrics['mae']))
c3.metric("RMSE", format_naira(metrics['rmse']))
st.divider()

# ── Inputs ────────────────────────────────────────────────────────────────────
st.subheader("Your Profile")

job_titles = sorted(df["job_title"].unique().tolist())
industries = sorted(df["industry"].unique().tolist())
locations  = sorted(df["location"].unique().tolist())
educations = sorted(df["education"].unique().tolist())
sizes      = sorted(df["company_size"].unique().tolist())

col1, col2 = st.columns(2)
with col1:
    job_title    = st.selectbox("Job Title",      job_titles)
    industry     = st.selectbox("Industry",       industries)
    location     = st.selectbox("Location",       locations)
with col2:
    education    = st.selectbox("Education",      educations)
    company_size = st.selectbox("Company Size",   sizes)
    experience   = st.slider("Years of Experience", 0, 20, 3)

st.divider()

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("Estimate My Salary", width="stretch"):

    # Encode inputs
    jt_enc  = le_dict["job_title"].transform([job_title])[0]
    ind_enc = le_dict["industry"].transform([industry])[0]
    loc_enc = le_dict["location"].transform([location])[0]
    edu_enc = le_dict["education"].transform([education])[0]
    siz_enc = le_dict["company_size"].transform([company_size])[0]

    X_input = pd.DataFrame([[jt_enc, ind_enc, experience, loc_enc, edu_enc, siz_enc]],
                            columns=features)

    predicted = model.predict(X_input)[0]
    low  = predicted * 0.85
    high = predicted * 1.15

    st.success("Salary Estimate Ready!")
    st.markdown("### Estimated Monthly Salary")

    st.markdown(
        "<h1 style='text-align:center;font-size:3.5rem;color:#2ecc71'>"
        + format_naira(predicted) +
        "</h1>",
        unsafe_allow_html=True
    )

    r1, r2 = st.columns(2)
    r1.metric("Low Estimate",  format_naira(low))
    r2.metric("High Estimate", format_naira(high))

    st.caption(
        "Annual: " + format_naira(predicted * 12) +
        " | Low: " + format_naira(low * 12) +
        " | High: " + format_naira(high * 12)
    )

    st.divider()

    # ── SHAP explanation ──────────────────────────────────────────────────────
    st.subheader("Why this estimate? (SHAP Explanation)")

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_input)

    feat_labels = ["Job Title", "Industry", "Experience", "Location", "Education", "Company Size"]
    shap_vals   = shap_values[0]

    shap_df = pd.DataFrame({
        "Feature": feat_labels,
        "SHAP Value": shap_vals,
        "Impact": ["Increases salary" if v > 0 else "Decreases salary" for v in shap_vals]
    }).sort_values("SHAP Value", key=abs, ascending=False)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors  = ["#2ecc71" if v > 0 else "#e74c3c" for v in shap_df["SHAP Value"]]
    bars    = ax.barh(shap_df["Feature"], shap_df["SHAP Value"], color=colors, height=0.5)
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("SHAP Value (impact on salary in NGN)")
    ax.set_title("Feature Contributions to Your Salary Estimate")
    for bar, val in zip(bars, shap_df["SHAP Value"]):
        ax.text(val + (5000 if val >= 0 else -5000),
                bar.get_y() + bar.get_height() / 2,
                format_naira(abs(val)), va="center",
                ha="left" if val >= 0 else "right", fontsize=7)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.dataframe(shap_df[["Feature","Impact"]].reset_index(drop=True),
                 hide_index=True, use_container_width=True)

st.divider()

# ── Market Insights ───────────────────────────────────────────────────────────
st.subheader("Market Insights")
tab1, tab2, tab3 = st.tabs(["Salary by Role", "Salary by Experience", "Salary by Industry"])

with tab1:
    avg_role = df.groupby("job_title")["salary_monthly_ngn"].mean().sort_values(ascending=True)
    fig, ax  = plt.subplots(figsize=(7, 5))
    bars     = ax.barh(avg_role.index, avg_role.values / 1000, color="#3498db", height=0.6)
    ax.set_xlabel("Avg Monthly Salary (NGN thousands)")
    ax.set_title("Average Salary by Job Title")
    for bar, val in zip(bars, avg_role.values):
        ax.text(val / 1000 + 5, bar.get_y() + bar.get_height() / 2,
                f"{val/1000:.0f}k", va="center", fontsize=7)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with tab2:
    bins      = [0, 2, 5, 8, 12, 20]
    labels    = ["0-2 yrs", "3-5 yrs", "6-8 yrs", "9-12 yrs", "13+ yrs"]
    df["exp_band"] = pd.cut(df["experience_years"], bins=bins, labels=labels)
    avg_exp   = df.groupby("exp_band", observed=True)["salary_monthly_ngn"].mean()
    fig, ax   = plt.subplots(figsize=(7, 3.5))
    ax.plot(avg_exp.index.astype(str), avg_exp.values / 1000,
            marker="o", color="#2ecc71", linewidth=2.5, markersize=8)
    ax.fill_between(range(len(avg_exp)), avg_exp.values / 1000, alpha=0.15, color="#2ecc71")
    ax.set_xlabel("Experience Band")
    ax.set_ylabel("Avg Monthly Salary (NGN thousands)")
    ax.set_title("Salary Growth with Experience")
    for i, val in enumerate(avg_exp.values):
        ax.text(i, val / 1000 + 15, f"{val/1000:.0f}k", ha="center", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with tab3:
    avg_ind = df.groupby("industry")["salary_monthly_ngn"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors  = ["#e74c3c" if i == avg_ind.index[-1] else "#3498db" for i in avg_ind.index]
    bars    = ax.barh(avg_ind.index, avg_ind.values / 1000, color=colors, height=0.5)
    ax.set_xlabel("Avg Monthly Salary (NGN thousands)")
    ax.set_title("Average Salary by Industry")
    for bar, val in zip(bars, avg_ind.values):
        ax.text(val / 1000 + 5, bar.get_y() + bar.get_height() / 2,
                f"{val/1000:.0f}k", va="center", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.divider()

# ── Feature Importance ────────────────────────────────────────────────────────
st.subheader("Overall Feature Importance")
feat_labels = ["Job Title", "Industry", "Experience", "Location", "Education", "Company Size"]
importances = pd.Series(model.feature_importances_, index=feat_labels).sort_values(ascending=True)
fig, ax     = plt.subplots(figsize=(7, 3.5))
plt.style.use("default")
max_val     = importances.max()
colors      = ["#e74c3c" if v == max_val else "#3498db" for v in importances.values]
bars        = ax.barh(importances.index, importances.values * 100, color=colors, height=0.5)
ax.set_xlabel("Importance (%)")
ax.set_title("What Drives Salary the Most?")
for bar, val in zip(bars, importances.values):
    ax.text(val * 100 + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val*100:.1f}%", va="center", fontsize=8)
plt.tight_layout()
st.pyplot(fig)
plt.close()

st.divider()

# ── Coefficients expander ─────────────────────────────────────────────────────
with st.expander("Technical Details"):
    st.markdown(
        "- **Algorithm:** Random Forest Regressor\n"
        "- **Trees:** 200 estimators\n"
        "- **Max Depth:** 8\n"
        "- **Explainability:** SHAP TreeExplainer\n"
        "- **Samples:** " + str(len(df)) + " Nigerian salary data points\n"
        "- **Features:** Job Title, Industry, Experience, Location, Education, Company Size\n"
        "- **Target:** Monthly salary in NGN\n"
        "- **Train/Test Split:** 80/20"
    )