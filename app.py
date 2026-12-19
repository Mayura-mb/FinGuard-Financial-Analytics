import streamlit as st
import joblib
import xgboost as xgb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
credit_preprocessor = joblib.load(MODELS_DIR / "credit_preprocessor.pkl")

credit_xgb_model = xgb.XGBClassifier()
credit_xgb_model.load_model(str(MODELS_DIR / "credit_xgb_model.json"))

complaint_model = joblib.load(MODELS_DIR / "complaint_model.pkl")

st.set_page_config(
    page_title="FinGuard",
    page_icon="🛡️",
    layout="wide"
)


import base64
from pathlib import Path

background_path = BASE_DIR / "images" / "finguard_bg.png"

with open(background_path, "rb") as image_file:
    background_base64 = base64.b64encode(image_file.read()).decode()

css = """
<style>
.main {
    padding-top: 2rem;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.stApp {
    background-image:
        linear-gradient(
            rgba(255, 255, 255, 0.72),
            rgba(255, 255, 255, 0.72)
        ),
        url("data:image/png;base64,BACKGROUND_IMAGE");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

.card, .metric-card {
    background: rgba(255, 255, 255, 0.92);
    padding: 25px;
    border-radius: 15px;
    border: 1px solid rgba(111, 168, 220, 0.35);
    box-shadow: 0 4px 15px rgba(60, 100, 150, 0.07);
    margin-bottom: 20px;
}

.card h3 {
    margin-bottom: 10px;
    color: #17365D;
}

.metric-card {
    text-align: center;
}

.metric-card h2 {
    margin-bottom: 5px;
}

.sidebar-title {
    font-size: 25px;
    font-weight: 700;
    color: #17365D;
}

.small-text {
    color: #526579;
    font-size: 14px;
}

[data-testid="stSidebar"] {
    background: rgba(240, 247, 255, 0.97);
    border-right: 1px solid #D6E7F8;
}

h1, h2, h3 {
    color: #17365D;
}
</style>
"""

css = css.replace("BACKGROUND_IMAGE", background_base64)
st.markdown(css, unsafe_allow_html=True)

st.sidebar.markdown(
    '<div class="sidebar-title">🛡️ FinGuard</div>',
    unsafe_allow_html=True
)

st.sidebar.write("Financial Analytics Platform")





pages = ["Dashboard", "Credit Risk Predictor", "Complaint Intelligence"]

if "navigation_page" not in st.session_state:
    st.session_state["navigation_page"] = "Dashboard"

def sync_navigation():
    st.session_state["navigation_page"] = st.session_state["sidebar_navigation"]

if "sidebar_navigation" not in st.session_state:
    st.session_state["sidebar_navigation"] = st.session_state["navigation_page"]

page = st.sidebar.radio(
    "Navigation",
    pages,
    key="sidebar_navigation",
    on_change=sync_navigation
)

page = st.session_state["navigation_page"]


st.sidebar.divider()

st.sidebar.success("Credit Risk Model Loaded")
st.sidebar.success("Complaint Model Loaded")







if page == "Dashboard":

    st.title("🛡️ FinGuard")
    st.subheader("Intelligent Financial Analytics Platform")

    st.write(
        "A machine learning-powered platform for credit risk assessment "
        "and customer complaint intelligence."
    )

    st.divider()

    st.markdown("### Performance at a Glance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Credit Model", "XGBoost")

    with col2:
        st.metric("Credit ROC-AUC", "95.51%")

    with col3:
        st.metric("Complaint Model", "LinearSVC")

    with col4:
        st.metric("Complaint Accuracy", "67.68%")

    st.caption(
        "Metrics are from offline model evaluation, not live production monitoring."
    )

    st.divider()

    st.markdown("### Model Evaluation")

    import pandas as pd
    from pathlib import Path

    credit_metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        "Score (%)": [94.03, 97.42, 74.68, 84.55, 95.51]
    })

    complaint_metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Macro F1-Score", "Weighted F1-Score"],
        "Score (%)": [67.68, 61.80, 66.80]
    })

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Credit Risk Model")

        st.bar_chart(
            credit_metrics,
            x="Metric",
            y="Score (%)",
            y_label="Score (%)",
            height=350
        )

        st.caption(
            "Recall is lower than precision, so the model may miss "
            "some actual loan defaults."
        )

    with col2:
        st.markdown("#### Complaint Classification Model")

        st.bar_chart(
            complaint_metrics,
            x="Metric",
            y="Score (%)",
            y_label="Score (%)",
            height=350
        )

        st.caption(
            "Macro F1 evaluates performance across categories with "
            "equal importance for each category."
        )

    st.divider()


    st.markdown("### Platform Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
            <h3>💳 Credit Risk Predictor</h3>
            <p>
            Estimate the probability of loan default from applicant
            and loan information.
            </p>
            <p class="small-text">
            XGBoost • Binary Classification
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Credit Risk Predictor",
            key="open_credit_button",
            use_container_width=True
        ):
            st.session_state["navigation_page"] = "Credit Risk Predictor"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="card">
            <h3>📩 Complaint Intelligence</h3>
            <p>
            Categorize customer complaints and flag potentially urgent
            cases using text analysis and priority rules.
            </p>
            <p class="small-text">
            TF-IDF + LinearSVC • NLP
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Complaint Intelligence",
            key="open_complaint_button",
            use_container_width=True
        ):
            st.session_state["navigation_page"] = "Complaint Intelligence"
            st.rerun()

    st.divider()

    st.markdown("### Project Capabilities")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>🤖</h2>
            <b>Predictive Analytics</b>
            <p class="small-text">Loan default risk estimation</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>📝</h2>
            <b>Natural Language Processing</b>
            <p class="small-text">Automated complaint categorization</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2>📊</h2>
            <b>Decision Support</b>
            <p class="small-text">Structured risk and priority insights</p>
        </div>
        """, unsafe_allow_html=True)


elif page == "Credit Risk Predictor":
    st.title("💳 Credit Risk Predictor")
    st.write("Estimate loan default probability using applicant and loan details.")

    with st.form("credit_risk_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=20, max_value=100, value=28)
            income = st.number_input("Annual Income", min_value=0, value=60000)
            home = st.selectbox(
                "Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]
            )
            emp_length = st.number_input(
                "Employment Length (years)", min_value=0, max_value=60, value=4
            )
            intent = st.selectbox(
                "Loan Intent",
                ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
                 "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
            )
            grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])

        with col2:
            loan_amount = st.number_input("Loan Amount", min_value=0, value=10000)
            interest_rate = st.number_input(
                "Interest Rate (%)", min_value=0.0, max_value=100.0, value=10.0
            )
            loan_percent_income = st.number_input(
                "Loan / Income Ratio", min_value=0.0, max_value=1.0,
                value=0.17, step=0.01
            )
            previous_default = st.selectbox(
                "Previous Default on File", ["N", "Y"]
            )
            credit_history = st.number_input(
                "Credit History Length (years)", min_value=0, max_value=50, value=5
            )

        submitted = st.form_submit_button(
            "Assess Credit Risk", use_container_width=True
        )

    if submitted:
        if income <= 0:
            st.error("Annual income must be greater than zero.")
        elif loan_amount <= 0:
            st.error("Loan amount must be greater than zero.")
        elif emp_length > age - 18:
            st.error("Employment length seems invalid for this applicant's age.")
        elif credit_history > age - 18:
            st.error("Credit history length seems invalid for this applicant's age.")
        else:
            import pandas as pd

            input_data = pd.DataFrame([{
                "person_age": age,
                "person_income": income,
                "person_home_ownership": home,
                "person_emp_length": emp_length,
                "loan_intent": intent,
                "loan_grade": grade,
                "loan_amnt": loan_amount,
                "loan_int_rate": interest_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": previous_default,
                "cb_person_cred_hist_length": credit_history
            }])

            processed_data = credit_preprocessor.transform(input_data)
            probability = credit_xgb_model.predict_proba(processed_data)[0, 1]

            if probability < 0.10:
                risk = "Low"
            elif probability < 0.30:
                risk = "Medium"
            else:
                risk = "High"

            st.divider()
            st.subheader("Risk Assessment Results")

            col1, col2 = st.columns(2)
            col1.metric("Default Probability", f"{probability:.2%}")
            col2.metric("Risk Level", risk)

            if risk == "Low":
                st.success("The model estimates a relatively low probability of default.")
            elif risk == "Medium":
                st.warning("The model estimates a moderate probability of default.")
            else:
                st.error("The model estimates a high probability of default.")

            st.caption(
                "For educational purposes only. This estimate should not be "
                "used as the sole basis for a lending decision."
            )

elif page == "Complaint Intelligence":
    st.title("📩 Complaint Intelligence")
    st.write(
        "Classify customer complaints and identify potentially urgent cases."
    )

    st.markdown("### Complaint Details")

    complaint_text = st.text_area(
        "Enter the customer's complaint",
        placeholder="Example: I noticed an unauthorized transaction on my account...",
        height=180
    )

    if st.button("Analyze Complaint", use_container_width=True):
        if not complaint_text.strip():
            st.warning("Please enter a complaint before analyzing.")
        else:
            import re

            def clean_complaint(text):
                text = str(text).lower()
                text = re.sub(r"x{2,}", " ", text)
                text = re.sub(r"[^a-z\s]", " ", text)
                text = re.sub(r"\s+", " ", text)
                return text.strip()

            cleaned_complaint = clean_complaint(complaint_text)
            category = complaint_model.predict([cleaned_complaint])[0]

            priority_words = [
                "fraud", "unauthorized", "stolen", "scam",
                "identity theft", "money missing", "blocked"
            ]

            priority = (
                "High"
                if any(word in complaint_text.lower() for word in priority_words)
                else "Normal"
            )

            st.divider()
            st.markdown("### Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Predicted Category**")
                st.info(category)

            with col2:
                st.markdown("**Assigned Priority**")
                if priority == "High":
                    st.error("🔴 High")
                else:
                    st.success("🟢 Normal")

            st.caption(
                "Priority is assigned using keyword-based rules. "
                "Review urgent complaints before taking action."
            )

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px 0; color:#888;">
        <p><b>FinGuard</b> · Intelligent Financial Analytics</p>
        <p style="font-size:12px;">
            Machine Learning · NLP · Decision Support
        </p>
        <p style="font-size:11px;">
            For educational and analytical purposes only.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

