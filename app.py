"""
app.py
------
Interactive Streamlit application for the Corporate Credit Risk Decision
Engine. Risk analysts can either assess a single company through a form,
or upload a CSV of companies for batch scoring. Every prediction is
accompanied by a SHAP-based explanation and a plain-English decision
recommendation.

Usage:
    streamlit run app.py
"""

import io
import os
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import explainability as explainability_module
from src import model as model_module
from src import preprocessor as preprocessor_module
from src import security as security_module
from train import run_training_pipeline

MODEL_ARTIFACT_PATH: str = os.path.join("models", "risk_model.pkl")
SALT_PATH: str = os.path.join("models", "anonymization_salt.key")

DECISION_COLORS: Dict[str, str] = {
    "Approve": "#1E8E3E",
    "Manual Review": "#E8A400",
    "Reject": "#D93025",
}

RAW_FINANCIAL_FIELDS: List[str] = [
    "revenue",
    "ebitda",
    "ebit",
    "current_assets",
    "current_liabilities",
    "total_equity",
    "total_debt",
    "interest_expense",
    "free_cash_flow",
]


@st.cache_resource(show_spinner=False)
def load_model_bundle(artifact_path: str) -> Dict[str, Any]:
    """
    Load and cache the trained model bundle (classifier, scaler, feature
    columns, metadata) so it is only deserialized once per session.

    Args:
        artifact_path (str): Filesystem path to the joblib model artifact.

    Returns:
        Dict[str, Any]: The loaded model bundle.
    """
    return model_module.load_artifacts(artifact_path)


@st.cache_resource(show_spinner=False)
def load_shap_explainer(_classifier: Any) -> Any:
    """
    Build and cache a SHAP TreeExplainer for the loaded classifier.

    Args:
        _classifier (Any): The fitted classifier (prefixed with an
            underscore so Streamlit does not attempt to hash it).

    Returns:
        Any: A shap.TreeExplainer instance bound to the classifier.
    """
    return explainability_module.build_shap_explainer(_classifier)


def build_single_company_input_form() -> Dict[str, Any]:
    """
    Render the Streamlit input widgets for a single company's raw
    financial statement fields and return the collected values.

    Returns:
        Dict[str, Any]: A dictionary of raw input field values keyed by
            their internal field names.
    """
    st.subheader("Company Information")
    company_name: str = st.text_input("Company Name (Raw - Will Be Anonymized)", value="Acme Manufacturing Ltd")

    input_columns_top: List[Any] = st.columns(3)
    with input_columns_top[0]:
        sector: str = st.selectbox("Sector", options=preprocessor_module.SECTORS)
    with input_columns_top[1]:
        country: str = st.selectbox("Country", options=preprocessor_module.COUNTRIES)
    with input_columns_top[2]:
        years_in_business: int = st.number_input("Years in Business", min_value=0, max_value=200, value=12)

    number_of_employees: int = st.number_input("Number of Employees", min_value=1, max_value=500000, value=250)

    st.subheader("Financial Statement Figures (Annual, Base Currency Units)")
    input_columns_a: List[Any] = st.columns(3)
    with input_columns_a[0]:
        revenue: float = st.number_input("Revenue", min_value=0.0, value=10_000_000.0, step=100_000.0)
    with input_columns_a[1]:
        ebitda: float = st.number_input("EBITDA", value=1_500_000.0, step=50_000.0)
    with input_columns_a[2]:
        ebit: float = st.number_input("EBIT", value=1_100_000.0, step=50_000.0)

    input_columns_b: List[Any] = st.columns(3)
    with input_columns_b[0]:
        current_assets: float = st.number_input("Current Assets", min_value=0.0, value=4_500_000.0, step=100_000.0)
    with input_columns_b[1]:
        current_liabilities: float = st.number_input(
            "Current Liabilities", min_value=0.01, value=3_200_000.0, step=100_000.0
        )
    with input_columns_b[2]:
        total_equity: float = st.number_input("Total Equity", min_value=0.01, value=5_500_000.0, step=100_000.0)

    input_columns_c: List[Any] = st.columns(3)
    with input_columns_c[0]:
        total_debt: float = st.number_input("Total Debt", min_value=0.01, value=4_800_000.0, step=100_000.0)
    with input_columns_c[1]:
        interest_expense: float = st.number_input(
            "Interest Expense", min_value=0.01, value=310_000.0, step=10_000.0
        )
    with input_columns_c[2]:
        free_cash_flow: float = st.number_input("Free Cash Flow", value=850_000.0, step=50_000.0)

    return {
        "company_name": company_name,
        "sector": sector,
        "country": country,
        "years_in_business": years_in_business,
        "number_of_employees": number_of_employees,
        "revenue": revenue,
        "ebitda": ebitda,
        "ebit": ebit,
        "current_assets": current_assets,
        "current_liabilities": current_liabilities,
        "total_equity": total_equity,
        "total_debt": total_debt,
        "interest_expense": interest_expense,
        "free_cash_flow": free_cash_flow,
    }


def assess_single_company(
    raw_inputs: Dict[str, Any],
    model_bundle: Dict[str, Any],
    shap_explainer: Any,
    anonymization_salt: str,
) -> Dict[str, Any]:
    """
    Run the full assessment pipeline for a single company: anonymize its
    identifier, compute financial ratios, engineer features, predict its
    default probability, and generate an explainable decision.

    Args:
        raw_inputs (Dict[str, Any]): Raw form field values for one company.
        model_bundle (Dict[str, Any]): Loaded model bundle from load_model_bundle.
        shap_explainer (Any): A SHAP explainer bound to the loaded classifier.
        anonymization_salt (str): Salt used for identifier anonymization.

    Returns:
        Dict[str, Any]: A dictionary containing the anonymized ID, computed
            ratios, default probability, decision, and explanation text.
    """
    single_row_frame: pd.DataFrame = pd.DataFrame([raw_inputs])
    anonymized_id: str = security_module.anonymize_company_id(raw_inputs["company_name"], anonymization_salt)

    ratio_frame: pd.DataFrame = preprocessor_module.compute_financial_ratios(single_row_frame)
    cleaned_frame: pd.DataFrame = preprocessor_module.handle_missing_values(ratio_frame)
    encoded_frame, _ = preprocessor_module.engineer_features(cleaned_frame)

    feature_columns: List[str] = model_bundle["feature_columns"]
    aligned_frame: pd.DataFrame = preprocessor_module.align_feature_columns(encoded_frame, feature_columns)

    scaled_features, _ = preprocessor_module.scale_features(aligned_frame, feature_columns, model_bundle["scaler"])
    default_probability: float = float(
        model_module.predict_default_probability(model_bundle["classifier"], scaled_features)[0]
    )
    decision: str = explainability_module.generate_decision_recommendation(default_probability)

    shap_values: np.ndarray = explainability_module.compute_shap_values(shap_explainer, scaled_features)
    raw_feature_values: Dict[str, float] = {
        column: float(aligned_frame.iloc[0][column]) for column in feature_columns
    }
    top_drivers: List[Tuple[str, float, float]] = explainability_module.get_top_risk_drivers(
        shap_values[0], feature_columns, raw_feature_values, top_n=5
    )
    explanation_text: str = explainability_module.generate_explanation_text(top_drivers, default_probability, decision)

    return {
        "anonymized_id": anonymized_id,
        "ratios": {ratio: float(ratio_frame.iloc[0][ratio]) for ratio in preprocessor_module.RATIO_COLUMNS},
        "default_probability": default_probability,
        "decision": decision,
        "top_drivers": top_drivers,
        "explanation_text": explanation_text,
    }


def render_decision_card(decision: str, default_probability: float) -> None:
    """
    Render a colored decision recommendation card in the Streamlit UI.

    Args:
        decision (str): One of "Approve", "Manual Review", or "Reject".
        default_probability (float): The predicted probability of default.

    Returns:
        None
    """
    decision_color: str = DECISION_COLORS.get(decision, "#666666")
    st.markdown(
        f"""
        <div style="padding: 20px; border-radius: 10px; background-color: {decision_color}20;
                    border: 2px solid {decision_color}; text-align: center;">
            <h2 style="color: {decision_color}; margin: 0;">Decision: {decision}</h2>
            <p style="font-size: 18px; margin-top: 8px;">
                Predicted Default Probability: <b>{default_probability * 100:.2f}%</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_driver_chart(top_drivers: List[Tuple[str, float, float]]) -> None:
    """
    Render a horizontal bar chart of the top SHAP risk drivers for a
    single company assessment.

    Args:
        top_drivers (List[Tuple[str, float, float]]): Output of
            get_top_risk_drivers.

    Returns:
        None
    """
    driver_labels: List[str] = [
        explainability_module.RATIO_LABELS.get(name, name.replace("_", " ").title())
        for name, _, _ in reversed(top_drivers)
    ]
    driver_impacts: List[float] = [impact for _, impact, _ in reversed(top_drivers)]
    bar_colors: List[str] = ["#D93025" if impact > 0 else "#1E8E3E" for impact in driver_impacts]

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.barh(driver_labels, driver_impacts, color=bar_colors)
    axis.set_xlabel("SHAP Impact on Default Risk (log-odds)")
    axis.set_title("Top Risk Drivers")
    axis.axvline(0, color="black", linewidth=0.8)
    figure.tight_layout()
    st.pyplot(figure)


def render_ratio_table(ratios: Dict[str, float]) -> None:
    """
    Render a formatted table of the five core financial ratios.

    Args:
        ratios (Dict[str, float]): Mapping of ratio column name to value.

    Returns:
        None
    """
    display_frame: pd.DataFrame = pd.DataFrame(
        {
            "Ratio": [explainability_module.RATIO_LABELS[name] for name in ratios.keys()],
            "Value": [round(value, 3) for value in ratios.values()],
        }
    )
    st.table(display_frame)


def process_batch_file(
    uploaded_file: Any,
    model_bundle: Dict[str, Any],
    anonymization_salt: str,
) -> pd.DataFrame:
    """
    Process an uploaded CSV of raw company financials, producing anonymized
    identifiers, computed ratios, predicted default probabilities, and
    decision recommendations for every row.

    Args:
        uploaded_file (Any): A Streamlit UploadedFile object (CSV format).
        model_bundle (Dict[str, Any]): Loaded model bundle.
        anonymization_salt (str): Salt used for identifier anonymization.

    Returns:
        pd.DataFrame: Results dataframe with anonymized IDs, ratios,
            default probabilities, and decisions.
    """
    raw_batch_frame: pd.DataFrame = pd.read_csv(uploaded_file)

    anonymized_batch_frame: pd.DataFrame = security_module.anonymize_company_column(
        raw_batch_frame, column_name="company_name", salt=anonymization_salt
    )
    ratio_frame: pd.DataFrame = preprocessor_module.compute_financial_ratios(anonymized_batch_frame)
    cleaned_frame: pd.DataFrame = preprocessor_module.handle_missing_values(ratio_frame)
    encoded_frame, _ = preprocessor_module.engineer_features(cleaned_frame)

    feature_columns: List[str] = model_bundle["feature_columns"]
    aligned_frame: pd.DataFrame = preprocessor_module.align_feature_columns(encoded_frame, feature_columns)
    scaled_features, _ = preprocessor_module.scale_features(aligned_frame, feature_columns, model_bundle["scaler"])

    default_probabilities: np.ndarray = model_module.predict_default_probability(
        model_bundle["classifier"], scaled_features
    )
    decisions: List[str] = [
        explainability_module.generate_decision_recommendation(float(probability))
        for probability in default_probabilities
    ]

    results_frame: pd.DataFrame = pd.DataFrame(
        {
            "anonymized_company_id": ratio_frame["anonymized_company_id"],
            "current_ratio": ratio_frame["current_ratio"],
            "debt_to_equity": ratio_frame["debt_to_equity"],
            "ebitda_margin": ratio_frame["ebitda_margin"],
            "interest_coverage_ratio": ratio_frame["interest_coverage_ratio"],
            "free_cash_flow_ratio": ratio_frame["free_cash_flow_ratio"],
            "predicted_default_probability": default_probabilities,
            "decision": decisions,
        }
    )
    return results_frame


def render_single_company_page(model_bundle: Dict[str, Any], shap_explainer: Any, anonymization_salt: str) -> None:
    """
    Render the full "Single Company Assessment" page: input form, and
    (upon submission) the resulting decision card, ratio table, and risk
    driver chart.

    Args:
        model_bundle (Dict[str, Any]): Loaded model bundle.
        shap_explainer (Any): A SHAP explainer bound to the loaded classifier.
        anonymization_salt (str): Salt used for identifier anonymization.

    Returns:
        None
    """
    raw_inputs: Dict[str, Any] = build_single_company_input_form()

    if st.button("Assess Credit Risk", type="primary"):
        assessment_result: Dict[str, Any] = assess_single_company(
            raw_inputs, model_bundle, shap_explainer, anonymization_salt
        )

        st.divider()
        st.caption(f"Anonymized Company ID: `{assessment_result['anonymized_id']}`")
        render_decision_card(assessment_result["decision"], assessment_result["default_probability"])

        result_columns: List[Any] = st.columns(2)
        with result_columns[0]:
            st.subheader("Financial Ratios")
            render_ratio_table(assessment_result["ratios"])
        with result_columns[1]:
            st.subheader("Explainability")
            render_risk_driver_chart(assessment_result["top_drivers"])

        st.subheader("Analyst Narrative")
        st.info(assessment_result["explanation_text"])


def render_batch_page(model_bundle: Dict[str, Any], anonymization_salt: str) -> None:
    """
    Render the "Batch Scoring" page: file upload, processing, results
    preview, and a downloadable CSV of results.

    Args:
        model_bundle (Dict[str, Any]): Loaded model bundle.
        anonymization_salt (str): Salt used for identifier anonymization.

    Returns:
        None
    """
    st.subheader("Batch Scoring")
    st.write(
        "Upload a CSV file containing raw company financials with the following columns: "
        "`company_name, sector, country, years_in_business, number_of_employees, revenue, "
        "ebitda, ebit, current_assets, current_liabilities, total_equity, total_debt, "
        "interest_expense, free_cash_flow`."
    )
    uploaded_file: Any = st.file_uploader("Upload Company Financials CSV", type=["csv"])

    if uploaded_file is not None:
        with st.spinner("Scoring uploaded companies..."):
            results_frame: pd.DataFrame = process_batch_file(uploaded_file, model_bundle, anonymization_salt)

        st.success(f"Successfully scored {len(results_frame)} companies.")
        st.dataframe(results_frame, use_container_width=True)

        output_buffer: io.StringIO = io.StringIO()
        results_frame.to_csv(output_buffer, index=False)
        st.download_button(
            label="Download Results as CSV",
            data=output_buffer.getvalue(),
            file_name="credit_risk_batch_results.csv",
            mime="text/csv",
        )


def render_sidebar_metadata(model_bundle: Dict[str, Any]) -> None:
    """
    Render model metadata (training date, evaluation metrics) in the
    Streamlit sidebar for transparency and auditability.

    Args:
        model_bundle (Dict[str, Any]): Loaded model bundle.

    Returns:
        None
    """
    metadata: Dict[str, Any] = model_bundle.get("metadata", {})
    evaluation_metrics: Dict[str, Any] = metadata.get("evaluation_metrics", {})

    st.sidebar.header("Model Information")
    st.sidebar.write(f"**Model Type:** {metadata.get('model_type', 'N/A')}")
    st.sidebar.write(f"**Trained At:** {metadata.get('trained_at', 'N/A')}")
    st.sidebar.write(f"**Training Rows:** {metadata.get('number_of_training_rows', 'N/A')}")
    st.sidebar.divider()
    st.sidebar.subheader("Validation Metrics")
    st.sidebar.write(f"ROC AUC: {evaluation_metrics.get('roc_auc', 0):.3f}")
    st.sidebar.write(f"Accuracy: {evaluation_metrics.get('accuracy', 0):.3f}")
    st.sidebar.write(f"Precision: {evaluation_metrics.get('precision', 0):.3f}")
    st.sidebar.write(f"Recall: {evaluation_metrics.get('recall', 0):.3f}")
    st.sidebar.write(f"F1 Score: {evaluation_metrics.get('f1_score', 0):.3f}")
    st.sidebar.divider()
    st.sidebar.caption(
        "All company identifiers are anonymized via salted SHA-256 hashing "
        "before any processing, storage, or display occurs."
    )


def ensure_model_is_trained() -> None:
    """
    Guarantee that a trained model artifact exists on disk before the rest
    of the app attempts to load it. If no artifact is found (e.g. on a
    fresh cloud deployment where the .pkl file was not committed to
    version control), the full training pipeline is run automatically,
    once, on first boot.

    Returns:
        None
    """
    if os.path.exists(MODEL_ARTIFACT_PATH):
        return
    with st.spinner("First-time setup: generating synthetic data and training the model. This takes a few seconds..."):
        run_training_pipeline()


def main() -> None:
    """
    Application entry point: configure the page, load the model bundle,
    and render the selected page (single company or batch scoring).

    Returns:
        None
    """
    st.set_page_config(page_title="Corporate Credit Risk Decision Engine", layout="wide", page_icon="\U0001F4CA")
    st.title("Corporate Credit Risk Decision Engine")
    st.caption(
        "Bank-grade B2B credit risk assessment: privacy-preserving, explainable, and audit-ready."
    )

    ensure_model_is_trained()

    model_bundle: Dict[str, Any] = load_model_bundle(MODEL_ARTIFACT_PATH)
    shap_explainer: Any = load_shap_explainer(model_bundle["classifier"])
    anonymization_salt: str = security_module.load_or_create_salt(SALT_PATH)

    render_sidebar_metadata(model_bundle)

    page_selection: str = st.sidebar.radio("Navigation", options=["Single Company Assessment", "Batch Scoring"])

    if page_selection == "Single Company Assessment":
        render_single_company_page(model_bundle, shap_explainer, anonymization_salt)
    else:
        render_batch_page(model_bundle, anonymization_salt)


if __name__ == "__main__":
    main()
