# ============================================================
# BFLI Project — app.py
# Day 5: Streamlit Web Application
# Authors: [Your Name] | Thiagarajar School of Management
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="BFLI — Financial Vulnerability Index",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #3498db;
        margin: 0.5rem 0;
    }
    .vulnerable-card {
        background: #fff5f5;
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 4px solid #e74c3c;
    }
    .safe-card {
        background: #f0fff4;
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 4px solid #2ecc71;
    }
    .medium-card {
        background: #fffbf0;
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 4px solid #f39c12;
    }
    .insight-box {
        background: #eaf4fb;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 3px solid #2980b9;
    }
    .stMetric {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA & MODELS
# ============================================================

@st.cache_data
def load_data():
    df = pd.read_csv("findex_bfli.csv")
    return df

@st.cache_resource
def load_models():
    rf     = joblib.load("rf_model.pkl")
    lr     = joblib.load("lr_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return rf, lr, scaler

df           = load_data()
rf, lr, scaler = load_models()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8b/"
    "Tsm_logo.png/220px-Tsm_logo.png",
    use_container_width=True
)

st.sidebar.markdown("---")
st.sidebar.markdown("## 📊 Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "📊 BFLI Dashboard",
        "🔮 Vulnerability Predictor",
        "💡 Insights & Policy"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**About this App**

This tool constructs and visualizes the
**Behavioral Financial Literacy Index (BFLI)**
for India using Global Findex 2021 data.

**Data Source:** World Bank Global Findex 2021

**Model:** Logistic Regression + Random Forest

**Institution:** Thiagarajar School of Management
""")

# ============================================================
# PAGE 1: HOME
# ============================================================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-header">💰 Behavioral Financial Literacy Index</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-header">Measuring Financial Vulnerability at the '
        'Individual Respondent Level in India</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # Key stats row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="📋 Total Respondents",
            value="3,000",
            delta="India — Findex 2021"
        )
    with col2:
        vuln_pct = (df['BFLI_band'] == 'Low').mean() * 100
        st.metric(
            label="⚠️ Financially Vulnerable",
            value=f"{vuln_pct:.1f}%",
            delta=f"{int(vuln_pct*30)} respondents"
        )
    with col3:
        mean_bfli = df['BFLI_score'].mean()
        st.metric(
            label="📈 Mean BFLI Score",
            value=f"{mean_bfli:.3f}",
            delta="Out of 1.0"
        )
    with col4:
        account_pct = df['account_fin'].mean() * 100
        st.metric(
            label="🏦 Have Bank Account",
            value=f"{account_pct:.1f}%",
            delta="But literacy gap persists"
        )

    st.markdown("---")

    # Research gap explanation
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("### 🔍 The Research Gap")
        st.markdown("""
        Despite increasing financial inclusion in India, financial literacy
        remains uneven and difficult to measure at the individual respondent level.

        **Existing measures fail because:**
        - They rely on self-reported surveys
        - They measure access, not capability
        - They don't capture actual financial behavior

        **What BFLI does differently:**
        - Uses behavioral proxy indicators
        - Constructs an objective index using PCA
        - Predicts vulnerability using ML
        """)

    with col_right:
        st.markdown("### 📐 Methodology")
        st.markdown("""
        **Phase 1 — BFLI Construction**
        - 6 behavioral indicators from Global Findex
        - Validated using KMO, Bartlett's Test, Cronbach's α
        - PCA-derived weights for objectivity

        **Phase 2 — Vulnerability Prediction**
        - Binary classifier: Vulnerable vs Not Vulnerable
        - Logistic Regression (baseline) + Random Forest
        - 6 socioeconomic features as predictors

        **Key Finding:**
        > Demographic variables alone cannot predict
        > financial vulnerability — behavioral measurement
        > is necessary, not supplementary.
        """)

    st.markdown("---")
    st.markdown("### 📊 BFLI Validity Metrics")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <b>KMO Score</b><br>
            <span style="font-size:1.8rem;color:#3498db">0.654</span><br>
            Acceptable sampling adequacy
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <b>Bartlett's p-value</b><br>
            <span style="font-size:1.8rem;color:#2ecc71">0.000</span><br>
            PCA is appropriate
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <b>Cronbach's Alpha</b><br>
            <span style="font-size:1.8rem;color:#e67e22">0.619</span><br>
            Acceptable consistency
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="metric-card">
            <b>PC1 Variance</b><br>
            <span style="font-size:1.8rem;color:#9b59b6">35.4%</span><br>
            First component explains
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# PAGE 2: BFLI DASHBOARD
# ============================================================

elif page == "📊 BFLI Dashboard":

    st.markdown("## 📊 BFLI Dashboard — India 2021")
    st.markdown("Explore financial literacy patterns across demographics.")
    st.markdown("---")

    # ── Filters ──────────────────────────────────────────────
    st.markdown("### 🎛️ Filter Respondents")
    col1, col2, col3 = st.columns(3)

    with col1:
        gender_filter = st.multiselect(
            "Gender",
            options=[0, 1],
            default=[0, 1],
            format_func=lambda x: "Male" if x == 0 else "Female"
        )
    with col2:
        urban_filter = st.multiselect(
            "Location",
            options=[0, 1],
            default=[0, 1],
            format_func=lambda x: "Rural" if x == 0 else "Urban"
        )
    with col3:
        income_filter = st.multiselect(
            "Income Quintile",
            options=[1, 2, 3, 4, 5],
            default=[1, 2, 3, 4, 5],
            format_func=lambda x: f"Q{x} {'(Poorest)' if x==1 else '(Richest)' if x==5 else ''}"
        )

    # Apply filters
    filtered = df[
        (df['female'].isin(gender_filter)) &
        (df['urban'].isin(urban_filter)) &
        (df['inc_q'].isin(income_filter))
    ]

    st.markdown(f"**Showing {len(filtered):,} of {len(df):,} respondents**")
    st.markdown("---")

    # ── Row 1: BFLI Distribution ──────────────────────────────
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("#### BFLI Score Distribution")
        fig, ax = plt.subplots(figsize=(9, 4))
        t33 = filtered['BFLI_score'].quantile(0.33)
        t66 = filtered['BFLI_score'].quantile(0.66)
        sns.histplot(filtered['BFLI_score'], bins=40,
                     kde=True, color='steelblue', ax=ax)
        ax.axvline(t33, color='orange', linestyle='--',
                   linewidth=2, label=f'Low/Med: {t33:.2f}')
        ax.axvline(t66, color='red', linestyle='--',
                   linewidth=2, label=f'Med/High: {t66:.2f}')
        ax.set_xlabel('BFLI Score (0=Least Literate, 1=Most Literate)')
        ax.set_ylabel('Count')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### Vulnerability Bands")
        band_counts = filtered['BFLI_band'].value_counts()
        fig, ax = plt.subplots(figsize=(4, 4))
        colors = {
            'Low': '#e74c3c',
            'Medium': '#f39c12',
            'High': '#2ecc71'
        }
        band_order  = ['Low', 'Medium', 'High']
        band_vals   = [band_counts.get(b, 0) for b in band_order]
        band_colors = [colors[b] for b in band_order]
        ax.pie(band_vals, labels=band_order,
               colors=band_colors, autopct='%1.1f%%',
               startangle=90)
        ax.set_title('BFLI Bands')
        st.pyplot(fig)
        plt.close()

        # Band summary
        total = len(filtered)
        for band in band_order:
            count = band_counts.get(band, 0)
            pct   = count / total * 100 if total > 0 else 0
            color = colors[band]
            st.markdown(
                f'<div style="background:{color}22;padding:5px 10px;'
                f'border-radius:5px;margin:3px 0;border-left:3px solid {color}">'
                f'<b>{band}</b>: {count:,} ({pct:.1f}%)</div>',
                unsafe_allow_html=True
            )

    st.markdown("---")

    # ── Row 2: Behavioral Indicators ──────────────────────────
    st.markdown("#### 📋 Behavioral Indicator Adoption Rates")

    behav_cols  = ['account_fin', 'saved', 'borrowed',
                   'digital_payment', 'emergency_funds', 'merchant_digital']
    behav_names = ['Bank Account', 'Formal Savings', 'Formal Borrowing',
                   'Digital Payment', 'Emergency Funds', 'Merchant Digital']
    behav_means = [filtered[c].mean() * 100 for c in behav_cols]

    fig, ax = plt.subplots(figsize=(10, 4))
    bar_colors = ['#2ecc71' if v > 50 else '#e74c3c'
                  if v < 20 else '#f39c12' for v in behav_means]
    bars = ax.bar(behav_names, behav_means, color=bar_colors, alpha=0.85)
    ax.set_ylabel('Adoption Rate (%)')
    ax.set_title('Behavioral Financial Indicators — '
                 'Adoption Rates (Filtered Sample)')
    ax.set_ylim(0, 100)
    ax.axhline(y=50, color='gray', linestyle='--',
               alpha=0.5, label='50% threshold')
    for bar, val in zip(bars, behav_means):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + 1, f'{val:.1f}%', ha='center',
                fontsize=9, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=15)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Row 3: Demographic Breakdown ──────────────────────────
    st.markdown("#### 👥 BFLI by Demographics")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**By Gender**")
        gender_means = filtered.groupby('female')['BFLI_score'].mean()
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(['Male', 'Female'],
               [gender_means.get(0, 0), gender_means.get(1, 0)],
               color=['#3498db', '#e91e8c'], alpha=0.85)
        ax.set_ylabel('Mean BFLI Score')
        ax.set_ylim(0, 0.6)
        for i, val in enumerate(
            [gender_means.get(0, 0), gender_means.get(1, 0)]
        ):
            ax.text(i, val + 0.01, f'{val:.3f}', ha='center',
                    fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("**By Urban/Rural**")
        urban_means = filtered.groupby('urban')['BFLI_score'].mean()
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(['Rural', 'Urban'],
               [urban_means.get(0, 0), urban_means.get(1, 0)],
               color=['#e67e22', '#27ae60'], alpha=0.85)
        ax.set_ylabel('Mean BFLI Score')
        ax.set_ylim(0, 0.6)
        for i, val in enumerate(
            [urban_means.get(0, 0), urban_means.get(1, 0)]
        ):
            ax.text(i, val + 0.01, f'{val:.3f}', ha='center',
                    fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)
        plt.close()

    with col3:
        st.markdown("**By Income Quintile**")
        inc_means = filtered.groupby('inc_q')['BFLI_score'].mean()
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(inc_means.index, inc_means.values,
                'go-', linewidth=2, markersize=8)
        ax.set_xlabel('Income Quintile')
        ax.set_ylabel('Mean BFLI Score')
        ax.set_ylim(0, 0.6)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # ── Row 4: Education breakdown ────────────────────────────
    st.markdown("#### 🎓 BFLI by Education Level")
    educ_map   = {0: 'No Formal', 1: 'Primary',
                  2: 'Secondary', 3: 'Tertiary'}
    educ_means = filtered.groupby('educ')['BFLI_score'].mean()

    fig, ax = plt.subplots(figsize=(10, 3))
    educ_labels = [educ_map.get(i, str(i)) for i in educ_means.index]
    bars = ax.bar(educ_labels, educ_means.values,
                  color=['#e74c3c', '#e67e22', '#3498db', '#2ecc71'],
                  alpha=0.85)
    ax.set_ylabel('Mean BFLI Score')
    ax.set_title('Financial Literacy Increases with Education Level')
    ax.set_ylim(0, 0.7)
    for bar, val in zip(bars, educ_means.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + 0.01, f'{val:.3f}', ha='center',
                fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    st.pyplot(fig)
    plt.close()

# ============================================================
# PAGE 3: VULNERABILITY PREDICTOR
# ============================================================

elif page == "🔮 Vulnerability Predictor":

    st.markdown("## 🔮 Financial Vulnerability Predictor")
    st.markdown(
        "Enter individual characteristics to predict "
        "financial vulnerability risk."
    )
    st.markdown("---")

    col_input, col_result = st.columns([1, 1])

    with col_input:
        st.markdown("### 📝 Enter Individual Profile")

        gender = st.selectbox(
            "Gender",
            options=[0, 1],
            format_func=lambda x: "Male" if x == 0 else "Female"
        )
        age = st.slider("Age", min_value=15, max_value=99,
                        value=30, step=1)
        educ = st.selectbox(
            "Education Level",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "No Formal Education",
                1: "Primary Education",
                2: "Secondary Education",
                3: "Tertiary Education"
            }[x]
        )
        income = st.selectbox(
            "Income Quintile",
            options=[1, 2, 3, 4, 5],
            format_func=lambda x: {
                1: "Q1 — Poorest 20%",
                2: "Q2 — Lower Income",
                3: "Q3 — Middle Income",
                4: "Q4 — Upper Income",
                5: "Q5 — Richest 20%"
            }[x]
        )
        employed = st.selectbox(
            "Employment Status",
            options=[0, 1],
            format_func=lambda x: "Not Employed" if x == 0 else "Employed"
        )
        urban = st.selectbox(
            "Location",
            options=[0, 1],
            format_func=lambda x: "Rural" if x == 0 else "Urban"
        )

        predict_btn = st.button(
            "🔮 Predict Vulnerability", use_container_width=True
        )

    with col_result:
        st.markdown("### 📊 Prediction Result")

        if predict_btn:
            # Prepare input
            input_data = np.array([[gender, age, educ,
                                    income, employed, urban]])
            input_scaled = scaler.transform(input_data)

            # Predictions from both models
            lr_pred  = lr.predict(input_scaled)[0]
            lr_prob  = lr.predict_proba(input_scaled)[0][1]
            rf_pred  = rf.predict(input_scaled)[0]
            rf_prob  = rf.predict_proba(input_scaled)[0][1]

            # Ensemble probability (average)
            ensemble_prob = (lr_prob + rf_prob) / 2
            is_vulnerable = ensemble_prob >= 0.5

            # Risk level
            if ensemble_prob >= 0.70:
                risk_level = "HIGH RISK"
                card_class = "vulnerable-card"
                emoji      = "🔴"
                color      = "#e74c3c"
            elif ensemble_prob >= 0.45:
                risk_level = "MODERATE RISK"
                card_class = "medium-card"
                emoji      = "🟡"
                color      = "#f39c12"
            else:
                risk_level = "LOW RISK"
                card_class = "safe-card"
                emoji      = "🟢"
                color      = "#2ecc71"

            # Display result card
            st.markdown(f"""
            <div class="{card_class}">
                <h2 style="color:{color}">{emoji} {risk_level}</h2>
                <h3>Vulnerability Probability: {ensemble_prob*100:.1f}%</h3>
                <hr>
                <b>Logistic Regression:</b>
                    {lr_prob*100:.1f}% vulnerable<br>
                <b>Random Forest:</b>
                    {rf_prob*100:.1f}% vulnerable<br>
                <b>Ensemble (Average):</b>
                    {ensemble_prob*100:.1f}% vulnerable
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")

            # Probability gauge
            fig, ax = plt.subplots(figsize=(6, 1.5))
            ax.barh(['Risk'], [ensemble_prob],
                    color=color, height=0.5, alpha=0.85)
            ax.barh(['Risk'], [1 - ensemble_prob],
                    left=[ensemble_prob], color='#ecf0f1',
                    height=0.5, alpha=0.85)
            ax.axvline(x=0.5, color='black',
                       linestyle='--', linewidth=1.5)
            ax.set_xlim(0, 1)
            ax.set_xlabel('Vulnerability Probability')
            ax.set_title(f'Risk Score: {ensemble_prob*100:.1f}%')
            ax.text(ensemble_prob / 2, 0,
                    f'{ensemble_prob*100:.1f}%',
                    ha='center', va='center',
                    fontweight='bold', color='white', fontsize=12)
            ax.grid(False)
            ax.set_yticks([])
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Recommendation
            st.markdown("### 💡 Recommendation")
            if is_vulnerable:
                st.error("""
                **This individual shows signs of financial vulnerability.**

                Recommended interventions:
                - Enroll in financial literacy programs
                - Provide access to formal savings products
                - Offer micro-credit with financial counseling
                - Target through community-based outreach
                """)
            else:
                st.success("""
                **This individual appears financially resilient.**

                To maintain and improve:
                - Encourage investment in higher-return products
                - Promote digital payment adoption
                - Offer insurance and pension products
                - Provide advanced financial planning tools
                """)

        else:
            st.info(
                "👈 Enter the individual's profile on the left "
                "and click **Predict Vulnerability** to see results."
            )

            # Show sample profiles
            st.markdown("### 📋 Sample Profiles")
            sample_data = {
                'Profile': [
                    'Young Rural Female',
                    'Urban Educated Male',
                    'Middle-aged Employed'
                ],
                'Age': [22, 35, 42],
                'Education': ['Primary', 'Tertiary', 'Secondary'],
                'Income Q': ['Q1', 'Q4', 'Q3'],
                'Expected Risk': ['High', 'Low', 'Moderate']
            }
            st.dataframe(pd.DataFrame(sample_data),
                         use_container_width=True)

# ============================================================
# PAGE 4: INSIGHTS & POLICY
# ============================================================

elif page == "💡 Insights & Policy":

    st.markdown("## 💡 Insights & Policy Recommendations")
    st.markdown("Key findings and actionable recommendations "
                "for banks and policymakers.")
    st.markdown("---")

    # ── Model Performance ────────────────────────────────────
    st.markdown("### 🤖 Model Performance Summary")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("LR Accuracy", "60.5%", "Baseline model")
    with col2:
        st.metric("LR AUC-ROC", "0.590", "Weak-moderate")
    with col3:
        st.metric("RF Accuracy", "54.7%", "Tree model")
    with col4:
        st.metric("Vulnerable Recall", "28%", "Key limitation ⚠️")

    st.markdown("---")

    # ── Key Findings ─────────────────────────────────────────
    st.markdown("### 🔍 Key Research Findings")

    findings = [
        {
            "title": "📱 Digital Payment is the Strongest Literacy Signal",
            "detail": "Digital payment usage has the highest PC1 loading "
                      "(0.530) in the BFLI construction, surpassing even "
                      "formal account ownership. This signals a shift — "
                      "digital engagement is now the primary axis of "
                      "financial capability in India."
        },
        {
            "title": "⚠️ 39.6% of Indians are Financially Vulnerable",
            "detail": "Nearly 4 in 10 adults fall in the Low BFLI band, "
                      "indicating critical gaps in financial capability "
                      "despite high account ownership (77.3%). Access "
                      "does not equal literacy."
        },
        {
            "title": "🎓 Education is the Most Stable Predictor",
            "detail": "Education shows the highest permutation importance "
                      "(0.020) in predicting vulnerability. Every education "
                      "level adds approximately 12-13 points to BFLI score. "
                      "Primary-educated adults (54% of sample) are the most "
                      "at-risk group."
        },
        {
            "title": "👩 Gender Gap is Statistically Significant",
            "detail": "Males score 6.4 points higher than females on BFLI "
                      "(0.363 vs 0.299, p<0.001). Women are systematically "
                      "underserved by financial literacy initiatives and "
                      "require targeted interventions."
        },
        {
            "title": "🌾 Rural-Urban Gap is Counterintuitive",
            "detail": "Rural respondents score marginally higher than urban "
                      "(0.358 vs 0.316, p<0.001). Possible explanation: "
                      "rural individuals who engage with formal finance "
                      "(microfinance, SHGs) do so more actively than urban "
                      "individuals who hold passive accounts."
        },
        {
            "title": "📉 Demographics Cannot Replace Behavioral Measurement",
            "detail": "The model achieved only 28% recall for vulnerable "
                      "individuals — meaning 72% of at-risk people are "
                      "missed when using demographics alone. BFLI behavioral "
                      "measurement is necessary, not supplementary."
        }
    ]

    for f in findings:
        st.markdown(f"""
        <div class="insight-box">
            <b>{f['title']}</b><br>
            {f['detail']}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Policy Recommendations ────────────────────────────────
    st.markdown("### 🏛️ Policy Recommendations")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### For Banks (e.g., Federal Bank)")
        st.markdown("""
        1. **Segment customers by BFLI score** — not just account type
           or income. Low-BFLI customers need simpler products and
           financial counseling before complex offerings.

        2. **Prioritize women and primary-educated customers** for
           targeted financial literacy programs. These groups show the
           largest gaps in emergency fund preparedness (9.5% overall).

        3. **Use digital payment behavior as an early signal** — customers
           who adopt digital payments score significantly higher on BFLI.
           Incentivize digital onboarding.

        4. **Design micro-savings products** specifically for the 76.5%
           who do not save formally. Small, accessible savings products
           can bridge the access-to-literacy gap.
        """)

    with col2:
        st.markdown("#### For Policymakers")
        st.markdown("""
        1. **Redefine financial inclusion metrics** to include behavioral
           indicators — not just account penetration. The 77.3% account
           ownership rate masks a 39.6% vulnerability rate.

        2. **Target primary-education adults** (54% of sample) with
           community-based financial education. This single group
           accounts for the majority of vulnerable respondents.

        3. **Invest in women's financial literacy programs** — the gender
           gap is statistically significant and persistent across all
           income quintiles.

        4. **Leverage BFLI-type indices** for SDG monitoring. Current
           SDG indicators measure access; behavioral indices measure
           capability — a critical distinction for policy evaluation.
        """)

    st.markdown("---")

    # ── Limitations ──────────────────────────────────────────
    st.markdown("### ⚠️ Limitations & Future Work")

    st.warning("""
    **Acknowledged Limitations:**

    - **KMO = 0.654 and α = 0.619** — acceptable but not strong.
      The index is defensible and parsimonious, not definitive.
    - **AUC-ROC = 0.59** — weak-to-moderate discriminatory power.
      Demographic variables alone cannot fully predict vulnerability.
    - **Recall = 28%** for vulnerable class — the model misses 72%
      of at-risk individuals when using demographics alone.
    - **No state-level identifiers** in Findex microdata — regional
      analysis is limited to urban/rural classification.
    - **Cross-sectional data** — causal claims cannot be made.
    """)

    st.info("""
    **Future Research Directions:**

    - Collect primary survey data with direct financial literacy
      questions to validate BFLI against self-reported measures
    - Extend to longitudinal data to track BFLI changes over time
    - Include digital transaction data for real-time BFLI monitoring
    - Develop state-level BFLI using NFHS or NSS household surveys
    """)

    st.markdown("---")

    # ── Citation ─────────────────────────────────────────────
    st.markdown("### 📚 Data Source & Citation")
    st.markdown("""
    **Primary Data:**
    World Bank. (2021). *Global Financial Inclusion (Global Findex)
    Database 2021*. Washington, DC: World Bank.
    https://globalfindex.worldbank.org/

    **Institution:**
    Thiagarajar School of Management, Madurai

    **Course:**
    Applied Business Analytics (ABA) — Final Project
    """)