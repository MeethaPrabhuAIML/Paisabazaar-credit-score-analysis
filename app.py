import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Paisabazaar Credit Score Studio",
    page_icon="💳",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: #1e293b;
            border: 1px solid #334155;
            padding: 0.85rem 1rem;
            border-radius: 12px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #f8fafc !important;
        }
        .verdict-card {
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            border: 1px solid #334155;
            background-color: #1e293b;
            height: 100%;
        }
        .tip-box {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-left: 4px solid #38bdf8;
            border-radius: 8px;
            padding: 0.72rem 1rem;
            margin-bottom: 0.55rem;
            color: #e2e8f0;
            font-size: 0.92rem;
        }
        .footer-note {
            color: #64748b;
            font-size: 0.82rem;
            text-align: center;
            margin-top: 2rem;
            padding-top: 0.8rem;
            border-top: 1px solid #1e293b;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

TIER_COLORS = {"Good": "#10b981", "Standard": "#3b82f6", "Poor": "#ef4444"}


@st.cache_resource
def load_artifact():
    """Load the serialized Random Forest pipeline and metadata."""
    return joblib.load("credit_model.joblib")


@st.cache_data
def load_data():
    """Load the dataset and compute fallback medians/modes for single-row scoring."""
    df_local = pd.read_csv("dataset-2.csv")
    num_defaults = df_local.median(numeric_only=True).to_dict()
    cat_defaults = {
        col: df_local[col].mode()[0]
        for col in ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
    }
    return df_local, num_defaults, cat_defaults


def build_feature_row(
    annual_income,
    monthly_salary,
    outstanding_debt,
    total_emi,
    delay_days,
    num_delayed_pmt,
    util_ratio,
    credit_mix,
    num_defaults,
    cat_defaults,
    feature_columns,
):
    """Reconstruct engineered ratios and align columns with the training artifact."""
    row = {
        "Month": int(round(num_defaults["Month"])),
        "Age": float(num_defaults["Age"]),
        "Occupation": cat_defaults["Occupation"],
        "Annual_Income": annual_income,
        "Monthly_Inhand_Salary": monthly_salary,
        "Num_Bank_Accounts": float(num_defaults["Num_Bank_Accounts"]),
        "Num_Credit_Card": float(num_defaults["Num_Credit_Card"]),
        "Interest_Rate": float(num_defaults["Interest_Rate"]),
        "Num_of_Loan": float(num_defaults["Num_of_Loan"]),
        "Delay_from_due_date": delay_days,
        "Num_of_Delayed_Payment": num_delayed_pmt,
        "Changed_Credit_Limit": float(num_defaults["Changed_Credit_Limit"]),
        "Num_Credit_Inquiries": float(num_defaults["Num_Credit_Inquiries"]),
        "Credit_Mix": credit_mix,
        "Outstanding_Debt": outstanding_debt,
        "Credit_Utilization_Ratio": util_ratio,
        "Credit_History_Age": float(num_defaults["Credit_History_Age"]),
        "Payment_of_Min_Amount": cat_defaults["Payment_of_Min_Amount"],
        "Total_EMI_per_month": total_emi,
        "Amount_invested_monthly": float(num_defaults["Amount_invested_monthly"]),
        "Payment_Behaviour": cat_defaults["Payment_Behaviour"],
        "Monthly_Balance": float(num_defaults["Monthly_Balance"]),
        "Debt_to_Income": outstanding_debt / (annual_income + 1e-5),
        "EMI_to_Salary": total_emi / (monthly_salary + 1e-5),
        "Loan_Type_Count": 2,
    }
    return pd.DataFrame([row])[feature_columns]


def friendly_feature_name(raw_name: str) -> str:
    """Convert pipeline column names into plain-English labels."""
    clean = raw_name.replace("num__", "").replace("cat__", "")
    mapping = {
        "Outstanding_Debt": "Total Unpaid Debt",
        "Interest_Rate": "Loan Interest Rate",
        "Delay_from_due_date": "Days Paid Late",
        "Credit_Mix_Bad": "Credit Mix: Weak",
        "Credit_Mix_Good": "Credit Mix: Strong",
        "Credit_Mix_Standard": "Credit Mix: Average",
        "Credit_History_Age": "Credit History Length",
        "Num_Credit_Inquiries": "Recent Credit Checks",
        "Num_of_Delayed_Payment": "Late Payments Count",
        "Debt_to_Income": "Debt vs. Income",
        "EMI_to_Salary": "EMI vs. Salary",
        "Changed_Credit_Limit": "Credit Limit Shift",
        "Num_Bank_Accounts": "Bank Accounts",
        "Num_Credit_Card": "Credit Cards",
        "Annual_Income": "Yearly Income",
        "Monthly_Inhand_Salary": "Monthly Take-Home Pay",
        "Monthly_Balance": "Monthly Balance Left",
        "Credit_Utilization_Ratio": "Credit Limit Used (%)",
        "Total_EMI_per_month": "Monthly EMI",
        "Amount_invested_monthly": "Monthly Investments",
    }
    return mapping.get(clean, clean.replace("_", " "))


def apply_plotly_theme(fig, height=250):
    """Apply consistent transparent dark-mode styling to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=34, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(color="#e2e8f0", size=11),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor="#334155")
    fig.update_yaxes(gridcolor="#1e293b", linecolor="#334155")
    return fig


artifact = load_artifact()
df, num_defaults, cat_defaults = load_data()

model_name = artifact["model_name"]
pipeline = artifact["pipeline"]
le = artifact["label_encoder"]
feature_columns = artifact["feature_columns"]

# Sidebar
with st.sidebar:
    st.markdown("### Paisabazaar Studio")
    st.caption("Creditworthiness & risk decision support")
    st.divider()
    st.markdown(f"**Model:** {model_name}")
    st.markdown("**Validation:** Group split by `Customer_ID`")
    st.markdown("**Macro F1 (Test):** `0.6913`")
    st.divider()
    st.markdown("**10-Second Guide**")
    st.markdown(
        "1. **Check Score** to test a borrower and get what-if tips.\n"
        "2. **Portfolio** to slice 12,500 customers by job.\n"
        "3. **8-Month Journey** to trace one person over time."
    )

st.title("Paisabazaar Credit Score Studio")
st.caption("Interactive credit tier prediction, actionable score tips, and 8-month borrower tracking")

tab_check, tab_overview, tab_timeline = st.tabs(
    ["Check a Score & Get Advice", "Portfolio Overview", "8-Month Customer Journey"]
)

# ==========================================
# TAB 1: PREDICTOR + GAUGE + WHAT-IF TIPS
# ==========================================
with tab_check:
    preset = st.radio(
        "Quick-fill example borrower:",
        ["Typical Borrower", "Steady Borrower", "Struggling Borrower"],
        horizontal=True,
    )

    presets = {
        "Steady Borrower": {
            "annual_income": 95000.0,
            "monthly_salary": 7900.0,
            "outstanding_debt": 450.0,
            "total_emi": 80.0,
            "delay_days": 2.0,
            "num_delayed_pmt": 2.0,
            "util_ratio": 24.0,
            "credit_mix": "Good",
        },
        "Typical Borrower": {
            "annual_income": float(round(num_defaults["Annual_Income"], 2)),
            "monthly_salary": float(round(num_defaults["Monthly_Inhand_Salary"], 2)),
            "outstanding_debt": float(round(num_defaults["Outstanding_Debt"], 2)),
            "total_emi": float(round(num_defaults["Total_EMI_per_month"], 2)),
            "delay_days": float(num_defaults["Delay_from_due_date"]),
            "num_delayed_pmt": float(num_defaults["Num_of_Delayed_Payment"]),
            "util_ratio": float(round(num_defaults["Credit_Utilization_Ratio"], 1)),
            "credit_mix": cat_defaults["Credit_Mix"],
        },
        "Struggling Borrower": {
            "annual_income": 22000.0,
            "monthly_salary": 1850.0,
            "outstanding_debt": 3400.0,
            "total_emi": 260.0,
            "delay_days": 38.0,
            "num_delayed_pmt": 20.0,
            "util_ratio": 45.0,
            "credit_mix": "Bad",
        },
    }
    active = presets[preset]

    with st.form("score_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            annual_income = st.number_input("Yearly Income", 1000.0, 300000.0, active["annual_income"], step=1000.0)
            monthly_salary = st.number_input("Monthly Take-Home Pay", 100.0, 30000.0, active["monthly_salary"], step=100.0)
        with c2:
            outstanding_debt = st.number_input("Total Unpaid Debt", 0.0, 10000.0, active["outstanding_debt"], step=50.0)
            total_emi = st.number_input("Monthly Loan EMI", 0.0, 3000.0, active["total_emi"], step=10.0)
        with c3:
            delay_days = st.number_input("Average Days Paid Late", 0.0, 90.0, active["delay_days"], step=1.0)
            num_delayed_pmt = st.number_input("Late Payments Count", 0.0, 35.0, active["num_delayed_pmt"], step=1.0)
        with c4:
            util_ratio = st.number_input("Credit Limit Used (%)", 0.0, 100.0, active["util_ratio"], step=1.0)
            mix_options = ["Good", "Standard", "Bad"]
            credit_mix = st.selectbox(
                "Credit Mix Quality",
                mix_options,
                index=mix_options.index(active["credit_mix"]) if active["credit_mix"] in mix_options else 1,
            )
        submitted = st.form_submit_button("Check Credit Score", type="primary")

    if submitted:
        with st.spinner("Evaluating borrower profile..."):
            input_df = build_feature_row(
                annual_income, monthly_salary, outstanding_debt, total_emi,
                delay_days, num_delayed_pmt, util_ratio, credit_mix,
                num_defaults, cat_defaults, feature_columns,
            )
            pred_idx = pipeline.predict(input_df)[0]
            pred_label = le.inverse_transform([pred_idx])[0]
            probs = pipeline.predict_proba(input_df)[0]
            prob_map = {cls: float(p) for cls, p in zip(le.classes_, probs)}

        tier_notes = {
            "Good": "Strong profile — low repayment risk and easiest loan approval.",
            "Standard": "Average profile — generally eligible; tighter habits can lower rates.",
            "Poor": "High-risk profile — lenders may charge higher interest or decline.",
        }
        accent = TIER_COLORS[pred_label]
        readiness_score = round(
            (prob_map.get("Good", 0.0) * 100 + prob_map.get("Standard", 0.0) * 60), 1
        )

        left_col, right_col = st.columns([1.15, 1])
        with left_col:
            st.markdown(
                f"""
                <div class="verdict-card" style="border-left: 6px solid {accent};">
                    <div style="font-size:0.84rem; color:#94a3b8;">Predicted Credit Tier</div>
                    <div style="font-size:2.1rem; font-weight:700; color:{accent}; margin:0.1rem 0;">{pred_label}</div>
                    <div style="font-size:0.95rem; color:#e2e8f0;">{tier_notes[pred_label]}</div>
                    <div style="font-size:0.84rem; color:#94a3b8; margin-top:0.75rem;">
                        Good: <b>{prob_map.get('Good', 0)*100:.1f}%</b> ·
                        Standard: <b>{prob_map.get('Standard', 0)*100:.1f}%</b> ·
                        Poor: <b>{prob_map.get('Poor', 0)*100:.1f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_col:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=readiness_score,
                    title={"text": "Credit Readiness Index", "font": {"size": 14, "color": "#e2e8f0"}},
                    number={"suffix": "/100", "font": {"size": 26, "color": "#f8fafc"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                        "bar": {"color": accent},
                        "bgcolor": "#0f172a",
                        "steps": [
                            {"range": [0, 45], "color": "rgba(239,68,68,0.22)"},
                            {"range": [45, 75], "color": "rgba(59,130,246,0.22)"},
                            {"range": [75, 100], "color": "rgba(16,185,129,0.22)"},
                        ],
                    },
                )
            )
            gauge.update_layout(
                height=210,
                margin=dict(l=18, r=18, t=38, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
            )
            st.plotly_chart(gauge, width="stretch")

        # What-If Actionable Advice
        st.markdown("### How to Improve This Score")
        base_good_std = prob_map.get("Good", 0.0) + prob_map.get("Standard", 0.0)
        suggestions = []

        if delay_days > 5:
            new_delay = max(0.0, round(delay_days * 0.4))
            test_df = build_feature_row(
                annual_income, monthly_salary, outstanding_debt, total_emi,
                new_delay, max(0.0, num_delayed_pmt - 4), util_ratio, credit_mix,
                num_defaults, cat_defaults, feature_columns,
            )
            tp = {c: float(p) for c, p in zip(le.classes_, pipeline.predict_proba(test_df)[0])}
            gain = (tp.get("Good", 0.0) + tp.get("Standard", 0.0) - base_good_std) * 100
            if gain > 0.5:
                suggestions.append(
                    f"<b>Pay closer to the due date</b> (cut late days from <b>{delay_days:.0f}</b> to <b>{new_delay:.0f}</b>): "
                    f"raises Good/Standard probability by <b>+{gain:.1f}%</b>."
                )

        if outstanding_debt > 600:
            new_debt = round(outstanding_debt * 0.65)
            test_df = build_feature_row(
                annual_income, monthly_salary, new_debt, total_emi,
                delay_days, num_delayed_pmt, util_ratio, credit_mix,
                num_defaults, cat_defaults, feature_columns,
            )
            tp = {c: float(p) for c, p in zip(le.classes_, pipeline.predict_proba(test_df)[0])}
            gain = (tp.get("Good", 0.0) + tp.get("Standard", 0.0) - base_good_std) * 100
            if gain > 0.5:
                suggestions.append(
                    f"<b>Reduce unpaid debt by 35%</b> (from <b>{outstanding_debt:,.0f}</b> to <b>{new_debt:,.0f}</b>): "
                    f"raises Good/Standard probability by <b>+{gain:.1f}%</b>."
                )

        if credit_mix != "Good":
            next_mix = "Standard" if credit_mix == "Bad" else "Good"
            test_df = build_feature_row(
                annual_income, monthly_salary, outstanding_debt, total_emi,
                delay_days, num_delayed_pmt, util_ratio, next_mix,
                num_defaults, cat_defaults, feature_columns,
            )
            tp = {c: float(p) for c, p in zip(le.classes_, pipeline.predict_proba(test_df)[0])}
            gain = (tp.get("Good", 0.0) + tp.get("Standard", 0.0) - base_good_std) * 100
            if gain > 0.5:
                suggestions.append(
                    f"<b>Upgrade credit mix</b> (from <b>{credit_mix}</b> to <b>{next_mix}</b>): "
                    f"raises Good/Standard probability by <b>+{gain:.1f}%</b>."
                )

        if suggestions:
            for tip in suggestions:
                st.markdown(f'<div class="tip-box">{tip}</div>', unsafe_allow_html=True)
        else:
            st.info("Strong profile — maintaining on-time payments and low debt keeps this tier steady.")

# ==========================================
# TAB 2: PORTFOLIO OVERVIEW + DRIVERS
# ==========================================
with tab_overview:
    occ_filter = st.selectbox(
        "Filter portfolio by occupation:",
        ["All Occupations"] + sorted(df["Occupation"].unique()),
    )
    view_df = df if occ_filter == "All Occupations" else df[df["Occupation"] == occ_filter]

    tiers = ["Good", "Standard", "Poor"]
    counts = view_df["Credit_Score"].value_counts().reindex(tiers).fillna(0).astype(int)
    total_rows = max(len(view_df), 1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers", f"{view_df['Customer_ID'].nunique():,}", f"{len(view_df):,} records")
    m2.metric("Good", f"{counts['Good']:,}", f"{counts['Good']/total_rows*100:.1f}%")
    m3.metric("Standard", f"{counts['Standard']:,}", f"{counts['Standard']/total_rows*100:.1f}%")
    m4.metric("Poor", f"{counts['Poor']:,}", f"{counts['Poor']/total_rows*100:.1f}%")

    g1, g2, g3 = st.columns(3)

    with g1:
        fig1 = go.Figure(
            go.Bar(
                x=tiers,
                y=[counts[t] for t in tiers],
                marker_color=[TIER_COLORS[t] for t in tiers],
                text=[f"{counts[t]:,}" for t in tiers],
                textposition="outside",
            )
        )
        fig1.update_layout(title="Records by Credit Tier")
        st.plotly_chart(apply_plotly_theme(fig1), width="stretch")

    with g2:
        debt_avg = view_df.groupby("Credit_Score")["Outstanding_Debt"].mean().reindex(tiers).fillna(0)
        fig2 = go.Figure(
            go.Bar(
                x=tiers,
                y=debt_avg.values,
                marker_color="#f59e0b",
                text=[f"{v:,.0f}" for v in debt_avg.values],
                textposition="outside",
            )
        )
        fig2.update_layout(title="Average Unpaid Debt")
        st.plotly_chart(apply_plotly_theme(fig2), width="stretch")

    with g3:
        delay_avg = view_df.groupby("Credit_Score")["Delay_from_due_date"].mean().reindex(tiers).fillna(0)
        fig3 = go.Figure(
            go.Bar(
                x=tiers,
                y=delay_avg.values,
                marker_color="#38bdf8",
                text=[f"{v:.1f}d" for v in delay_avg.values],
                textposition="outside",
            )
        )
        fig3.update_layout(title="Average Days Past Due")
        st.plotly_chart(apply_plotly_theme(fig3), width="stretch")

    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["model"]
    if hasattr(clf, "feature_importances_"):
        feat_names = [friendly_feature_name(n) for n in prep.get_feature_names_out()]
        imp_df = (
            pd.DataFrame({"Feature": feat_names, "Importance": clf.feature_importances_})
            .sort_values("Importance", ascending=False)
            .head(8)
            .iloc[::-1]
        )
        fig_imp = go.Figure(
            go.Bar(
                x=imp_df["Importance"],
                y=imp_df["Feature"],
                orientation="h",
                marker_color="#38bdf8",
                text=[f"{v:.3f}" for v in imp_df["Importance"]],
                textposition="outside",
            )
        )
        fig_imp.update_layout(title="Top 8 Signals Driving the Model")
        st.plotly_chart(apply_plotly_theme(fig_imp, height=280), width="stretch")

    st.markdown("### Distribution & Correlation Checks")
    c_box, c_heat = st.columns([1.1, 1])

    with c_box:
        fig_box = go.Figure()
        for tier in tiers:
            sub = view_df[view_df["Credit_Score"] == tier]["Outstanding_Debt"]
            fig_box.add_trace(
                go.Box(
                    y=sub,
                    name=tier,
                    marker_color=TIER_COLORS[tier],
                    boxmean="sd",
                )
            )
        fig_box.update_layout(title="Unpaid Debt Spread by Credit Tier", yaxis_title="Debt")
        st.plotly_chart(apply_plotly_theme(fig_box, height=290), width="stretch")

    with c_heat:
        corr_cols = [
            "Annual_Income",
            "Monthly_Inhand_Salary",
            "Outstanding_Debt",
            "Total_EMI_per_month",
            "Delay_from_due_date",
            "Credit_Utilization_Ratio",
        ]
        corr_mat = view_df[corr_cols].corr().round(2)
        fig_heat = go.Figure(
            go.Heatmap(
                z=corr_mat.values,
                x=[friendly_feature_name(c) for c in corr_cols],
                y=[friendly_feature_name(c) for c in corr_cols],
                colorscale="RdBu",
                zmid=0,
                text=corr_mat.values,
                texttemplate="%{text:.2f}",
            )
        )
        fig_heat.update_layout(title="Key Financial Correlations")
        st.plotly_chart(apply_plotly_theme(fig_heat, height=290), width="stretch")

    with st.expander("Model Reliability, Data Audit & Conclusion"):
        st.markdown(
            "- **Missing-value audit:** `0` null values in `dataset-2.csv` (`100,000` rows, `28` columns, `12,500` customers); medians/modes still guard live form defaults.\n"
            "- **No customer leakage:** `GroupShuffleSplit` on `Customer_ID` keeps all 8 monthly records of a borrower in either train or test.\n"
            "- **Imbalance-aware metric:** Macro F1 (`0.6913`) was used alongside accuracy because `Standard` is the majority tier.\n"
            "- **Conclusion:** Unpaid debt (`Outstanding_Debt`) and lateness (`Delay_from_due_date`) correlate at `0.57` and separate credit tiers most clearly."
        )

# ==========================================
# TAB 3: 8-MONTH CUSTOMER JOURNEY
# ==========================================
with tab_timeline:
    sample_ids = sorted(df["Customer_ID"].unique())[:250]
    chosen_id = st.selectbox("Select a Customer ID:", sample_ids)

    cust_df = df[df["Customer_ID"] == chosen_id].sort_values("Month")
    st.caption(
        f"**{cust_df['Name'].iloc[0]}** · {cust_df['Occupation'].iloc[0]} · Age {int(cust_df['Age'].iloc[0])}"
    )

    t_left, t_right = st.columns([1.3, 1])
    with t_left:
        fig_t = go.Figure()
        fig_t.add_trace(
            go.Scatter(
                x=cust_df["Month"],
                y=cust_df["Delay_from_due_date"],
                mode="lines+markers",
                name="Days Late",
                line=dict(color="#38bdf8", width=2.5),
            )
        )
        fig_t.update_layout(title="Days Paid Late Across Months 1–8", xaxis_title="Month", yaxis_title="Days")
        st.plotly_chart(apply_plotly_theme(fig_t, height=260), width="stretch")

    with t_right:
        snap = cust_df[["Month", "Outstanding_Debt", "Delay_from_due_date", "Credit_Score"]].rename(
            columns={
                "Outstanding_Debt": "Debt",
                "Delay_from_due_date": "Days Late",
                "Credit_Score": "Tier",
            }
        )
        st.dataframe(snap, hide_index=True, width="stretch")

st.markdown(
    '<div class="footer-note">Paisabazaar Credit Score Case Study · Streamlit Decision-Support Dashboard</div>',
    unsafe_allow_html=True,
)