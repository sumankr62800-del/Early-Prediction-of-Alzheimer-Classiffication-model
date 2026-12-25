
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Dashboard of Early Prediction of Alzheimer  Classiffication model",
    page_icon="🧠",
    layout="wide"
)

# Dashboard styling
st.markdown("""
<style>
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 1rem;
}

[data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

.panel-divider {
    border-left: 2px solid #888888;
    height: 100%;
    min-height: 620px;
    margin: 0 auto;
}

.small-note {
    font-size: 12px;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Dashboard of Early Prediction of Alzheimer  Classiffication model")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model_path = (
    Path(__file__).parent
    / "models"
    / "alzheimer_research_classifier.pkl"
)

if not model_path.exists():
    st.error(f"Model file not found: {model_path}")
    st.stop()

try:
    package = joblib.load(model_path)
    model = package["model"]
    gene_names = [str(g) for g in package["gene_names"]]
    classes = package["classes"]

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


# --------------------------------------------------
# TWO-PANEL LAYOUT
# --------------------------------------------------

left, separator, right = st.columns(
    [1.05, 0.025, 2.5],
    gap="small"
)


# --------------------------------------------------
# LEFT PANEL
# --------------------------------------------------

with left:

    st.subheader("Upload Sample")

    uploaded_file = st.file_uploader(
        "Gene Expression CSV",
        type=["csv"]
    )

    st.caption("Required columns: Gene, Expression")

    st.divider()

    st.subheader("AD vs Control Scores")

    graph_placeholder = st.empty()

    if uploaded_file is None:
        st.info("Upload a CSV to view the graph.")


# Vertical divider
with separator:
    st.markdown(
        '<div class="panel-divider"></div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# RIGHT PANEL
# --------------------------------------------------

with right:

    st.subheader("Model Information")

    info1, info2 = st.columns(2)

    info1.metric(
        "Expected Model Genes",
        f"{len(gene_names):,}"
    )

    info2.metric(
        " ROC-AUC",
        f"{package['mean_lodo_roc_auc']:.4f}"
    )

    st.divider()

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            # Validate columns
            required_columns = {"Gene", "Expression"}

            if not required_columns.issubset(df.columns):
                st.error(
                    "CSV must contain Gene and Expression columns."
                )
                st.stop()

            # Clean data
            df = df[["Gene", "Expression"]].copy()

            df["Gene"] = df["Gene"].astype(str).str.strip()

            df["Expression"] = pd.to_numeric(
                df["Expression"],
                errors="coerce"
            )

            df = df[df["Gene"] != ""]

            df = df.drop_duplicates(
                subset="Gene",
                keep="first"
            )

            if df.empty:
                st.error("No valid gene records found.")
                st.stop()

            if df["Expression"].isna().any():
                st.error(
                    "Missing or non-numeric expression values found."
                )
                st.stop()

            # Gene matching
            sample_genes = set(df["Gene"])
            model_gene_set = set(gene_names)

            missing_genes = sorted(
                model_gene_set - sample_genes
            )

            extra_genes = sorted(
                sample_genes - model_gene_set
            )

            matched_genes = len(
                model_gene_set.intersection(sample_genes)
            )

            # Align to model gene order
            sample = (
                df.set_index("Gene")["Expression"]
                .reindex(gene_names)
                .to_numpy(dtype=float)
            )

            # Row-wise normalization
            sample_mean = np.nanmean(sample)
            sample_std = np.nanstd(sample)

            if not np.isfinite(sample_std) or sample_std == 0:
                st.error(
                    "Sample has zero or invalid expression variance."
                )
                st.stop()

            sample_norm_values = (
                sample - sample_mean
            ) / sample_std

            sample_norm = pd.DataFrame(
                [sample_norm_values],
                columns=gene_names
            )

            # Prediction
            prediction = model.predict(sample_norm)[0]

            probabilities = model.predict_proba(sample_norm)[0]

            class_probabilities = {
                classes[int(label)]: float(probability)
                for label, probability
                in zip(model.classes_, probabilities)
            }

            control_probability = class_probabilities["Control"]
            ad_probability = class_probabilities["AD"]

            prediction_name = classes[int(prediction)]

            # ------------------------------------------
            # INPUT VALIDATION
            # ------------------------------------------

            st.subheader("Input Validation")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Genes Detected",
                f"{len(sample_genes):,}"
            )

            c2.metric(
                "Matched Genes",
                f"{matched_genes:,}"
            )

            c3.metric(
                "Missing Genes",
                f"{len(missing_genes):,}"
            )

            st.caption(f"Extra genes: {len(extra_genes):,}")

            if missing_genes:
                st.warning(
                    "Missing features will be handled by "
                    "the model's median imputer."
                )
            else:
                st.success("All model genes are present.")

            with st.expander("View missing genes"):
                st.write(missing_genes[:100])

            st.divider()

            # ------------------------------------------
            # PREDICTION
            # ------------------------------------------

            st.subheader("Model Prediction")

            if prediction_name == "AD":
                st.error("🧠 Prediction: Alzheimer's Disease (AD)")
            else:
                st.success("✅ Prediction: Control")

            score1, score2 = st.columns(2)

            score1.metric(
                "Control Score",
                f"{control_probability * 100:.2f}%"
            )

            score2.metric(
                "AD Score",
                f"{ad_probability * 100:.2f}%"
            )

            # ------------------------------------------
            # LEFT PANEL GRAPH
            # ------------------------------------------

            fig, ax = plt.subplots(figsize=(4.5, 3.5))

            values = [
                control_probability * 100,
                ad_probability * 100
            ]

            labels = ["Control", "AD"]

            wedges, _, autotexts = ax.pie(
                values,
                labels=labels,
                autopct="%1.1f%%",
                startangle=90,
                colors=["#3B82F6", "#E59A45"],
                wedgeprops={"edgecolor": "white", "linewidth": 2}
            )

            ax.set_title("AD vs Control Model Scores")

            ax.axis("equal")

            fig.tight_layout()

            with left:
                graph_placeholder.pyplot(
                    fig,
                    use_container_width=True
                )

            plt.close(fig)

            st.divider()

            # ------------------------------------------
            # PREPROCESSING
            # ------------------------------------------

            with st.expander("Preprocessing Information"):

                st.write(f"Original mean: {sample_mean:.6f}")
                st.write(f"Original standard deviation: {sample_std:.6f}")
                st.write(
                    f"Normalized mean: "
                    f"{np.nanmean(sample_norm_values):.6f}"
                )
                st.write(
                    f"Normalized standard deviation: "
                    f"{np.nanstd(sample_norm_values):.6f}"
                )

        except Exception as e:
            st.error(f"Could not process file: {e}")

    else:

        st.info(
            "Upload a gene-expression CSV from the left panel "
            "to display validation and prediction results."
        )


