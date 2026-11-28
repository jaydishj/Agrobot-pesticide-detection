
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import time
import io
from PIL import Image
from datetime import datetime

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AgroBot | AI Pesticide Classifier",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.main {
    background-color: #f7faf7;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #176b3a;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
}

.result-card {
    padding: 20px;
    border-radius: 12px;
    background-color: #e9f7ef;
    border-left: 5px solid #198754;
    margin-bottom: 15px;
}

.warning-card {
    padding: 15px;
    border-radius: 10px;
    background-color: #fff3cd;
    border-left: 5px solid #ffc107;
}

.small-text {
    font-size: 13px;
    color: #64748b;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. MODEL CONFIGURATION
# =========================================================

MODEL_PATH = "pesticide_cnn_model.keras"

CLASS_LABELS = [
    "insecticide",
    "fungicide",
    "herbicide",
    "bactericide",
    "Rodenticide",
    "Nematicide",
    "Miticide"
]

IMAGE_SIZE = (128, 128)

# =========================================================
# 4. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource(show_spinner="Loading AgroBot AI model...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    MODEL_LOADED = True
    MODEL_ERROR = None

except Exception as e:
    model = None
    MODEL_LOADED = False
    MODEL_ERROR = str(e)

# =========================================================
# 5. CLASS INFORMATION
# =========================================================

PESTICIDE_INFO = {
    "insecticide": {
        "description": "Used to control insect pests affecting crops.",
        "target": "Insects",
        "mode_of_action": "May affect insect nervous-system function, growth or development.",
        "examples": "Different chemical and biological insect-control products",
        "application": "Application depends on the crop, target pest and approved product label."
    },

    "fungicide": {
        "description": "Used to prevent or manage fungal diseases in plants.",
        "target": "Fungi and fungal pathogens",
        "mode_of_action": "May interfere with fungal growth, reproduction or cellular processes.",
        "examples": "Different protective and systemic fungicide groups",
        "application": "Application depends on the crop, disease and approved product label."
    },

    "herbicide": {
        "description": "Used to control unwanted weeds and other undesirable plants.",
        "target": "Weeds",
        "mode_of_action": "May interfere with photosynthesis, amino-acid synthesis or other plant processes.",
        "examples": "Selective and non-selective weed-control products",
        "application": "Application depends on the crop, weed species and approved product label."
    },

    "bactericide": {
        "description": "Used to manage certain bacterial plant diseases.",
        "target": "Bacteria",
        "mode_of_action": "May affect bacterial growth or cellular processes.",
        "examples": "Different copper-based and other registered products",
        "application": "Application depends on the crop, bacterial disease and approved product label."
    },

    "Rodenticide": {
        "description": "Used to control rodents in agricultural settings.",
        "target": "Rats and mice",
        "mode_of_action": "Different products act through different biological mechanisms.",
        "examples": "Registered rodent-control products",
        "application": "Use only according to approved labels and applicable safety requirements."
    },

    "Nematicide": {
        "description": "Used to manage plant-parasitic nematodes.",
        "target": "Plant-parasitic nematodes",
        "mode_of_action": "May interfere with nematode movement, survival or biological functions.",
        "examples": "Different chemical and biological nematode-management products",
        "application": "Application depends on the crop, nematode species and approved product label."
    },

    "Miticide": {
        "description": "Used to manage mites affecting agricultural crops.",
        "target": "Plant-feeding mites",
        "mode_of_action": "May affect mite respiration, nervous-system function or development.",
        "examples": "Different registered mite-control products",
        "application": "Application depends on the crop, mite species and approved product label."
    }
}

# =========================================================
# 6. IMAGE ANALYSIS
# =========================================================

def analyse_image(img):

    img_array = np.array(img.convert("RGB")).astype(np.float32)

    brightness = float(np.mean(img_array))
    contrast = float(np.std(img_array))

    width, height = img.size

    if brightness < 50:
        brightness_status = "Very dark"
    elif brightness < 100:
        brightness_status = "Dark"
    elif brightness <= 200:
        brightness_status = "Normal"
    else:
        brightness_status = "Bright"

    if contrast < 30:
        contrast_status = "Low contrast"
    elif contrast < 65:
        contrast_status = "Moderate contrast"
    else:
        contrast_status = "High contrast"

    return {
        "width": width,
        "height": height,
        "format": img.format or "Unknown",
        "brightness": round(brightness, 2),
        "brightness_status": brightness_status,
        "contrast": round(contrast, 2),
        "contrast_status": contrast_status
    }

# =========================================================
# 7. MODEL PREDICTION
# =========================================================

def predict_pesticide(img):

    img = img.convert("RGB")
    resized_img = img.resize(IMAGE_SIZE)

    img_array = np.array(resized_img).astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    start_time = time.perf_counter()

    raw_output = model.predict(img_array, verbose=0)

    inference_time = time.perf_counter() - start_time

    # Handle model output
    if isinstance(raw_output, (list, tuple)):
        raw_output = raw_output[0]

    if isinstance(raw_output, dict):
        raw_output = next(iter(raw_output.values()))

    scores = np.asarray(raw_output).reshape(-1)

    if len(scores) != len(CLASS_LABELS):
        raise ValueError(
            f"Model returned {len(scores)} outputs, "
            f"but {len(CLASS_LABELS)} class labels are configured."
        )

    # Convert logits to softmax scores if necessary.
    # If the model already returns valid probabilities, retain them.
    if (
        np.all(scores >= 0)
        and np.all(scores <= 1)
        and np.isclose(np.sum(scores), 1.0, atol=0.02)
    ):
        probabilities = scores
    else:
        shifted_scores = scores - np.max(scores)
        exp_scores = np.exp(shifted_scores)
        probabilities = exp_scores / np.sum(exp_scores)

    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_LABELS[predicted_index]

    confidence = float(probabilities[predicted_index])

    # Top 3 predictions
    top_indices = np.argsort(probabilities)[::-1][:3]

    top_predictions = [
        {
            "Class": CLASS_LABELS[i],
            "Score (%)": round(float(probabilities[i]) * 100, 2)
        }
        for i in top_indices
    ]

    # Prediction margin
    sorted_scores = np.sort(probabilities)[::-1]

    if len(sorted_scores) > 1:
        prediction_margin = float(sorted_scores[0] - sorted_scores[1])
    else:
        prediction_margin = 0.0

    # Entropy analysis
    epsilon = 1e-10

    entropy = -np.sum(
        probabilities * np.log(probabilities + epsilon)
    )

    normalized_entropy = entropy / np.log(len(CLASS_LABELS))

    # These are provisional display thresholds.
    # Validate thresholds using a separate validation dataset.
    if confidence >= 0.85:
        confidence_category = "High model score"
    elif confidence >= 0.70:
        confidence_category = "Moderate model score"
    else:
        confidence_category = "Low model score"

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "top_predictions": top_predictions,
        "prediction_margin": prediction_margin,
        "entropy": float(entropy),
        "normalized_entropy": float(normalized_entropy),
        "confidence_category": confidence_category,
        "inference_time": inference_time
    }

# =========================================================
# 8. SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# =========================================================
# 9. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/2909/2909761.png",
    width=90
)

st.sidebar.title("AgroBot")
st.sidebar.caption("AI-Powered Agricultural Classification")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Pesticide Classification",
        "Prediction History",
        "Model Information",
        "About AgroBot"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Model Status")

if MODEL_LOADED:
    st.sidebar.success("AI Model Loaded")
else:
    st.sidebar.error("Model Not Loaded")
    st.sidebar.caption(MODEL_ERROR)

st.sidebar.markdown("---")
st.sidebar.caption("Developed by Jaydish Kennedy")

# =========================================================
# 10. HOME PAGE
# =========================================================

if page == "Home":

    st.markdown(
        '<div class="main-title">🌱 AgroBot</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'AI-Based Pesticide Image Classification System Using Deep Learning'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("## Welcome to AgroBot")

    st.write(
        """
        AgroBot is a deep-learning-based image classification application
        designed to classify images into seven configured pesticide
        categories using a trained Convolutional Neural Network (CNN).

        The application provides model scores, alternative predictions,
        image characteristics and downloadable prediction reports.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Classification Classes", "7")

    with col2:
        st.metric("Input Image Size", "128 × 128")

    with col3:
        st.metric("Model Architecture", "CNN")

    st.divider()

    st.markdown("### Available Features")

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:
        st.markdown("""
        - AI-based image classification
        - Top-3 predicted categories
        - Class-wise model scores
        - Prediction margin analysis
        """)

    with feature_col2:
        st.markdown("""
        - Entropy-based score analysis
        - Image brightness and contrast
        - Inference-time measurement
        - Downloadable CSV reports
        """)

    st.info(
        "Upload an image under Pesticide Classification to begin."
    )

# =========================================================
# 11. CLASSIFICATION PAGE
# =========================================================

elif page == "Pesticide Classification":

    st.title("🔬 Pesticide Image Classification")

    st.write(
        "Upload an image to obtain the model's predicted category."
    )

    if not MODEL_LOADED:

        st.error(
            "The trained model could not be loaded. "
            "Check the model file and its path."
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            try:
                img = Image.open(uploaded_file).convert("RGB")

                col1, col2 = st.columns([1, 1])

                with col1:
                    st.subheader("Uploaded Image")
                    st.image(
                        img,
                        caption="Input Image",
                        use_container_width=True
                    )

                with col2:

                    st.subheader("Image Information")

                    image_details = analyse_image(img)

                    st.write(
                        f"**Dimensions:** "
                        f"{image_details['width']} × "
                        f"{image_details['height']}"
                    )

                    st.write(
                        f"**Format:** {image_details['format']}"
                    )

                    st.write(
                        f"**Brightness:** "
                        f"{image_details['brightness']}"
                    )

                    st.write(
                        f"**Brightness Status:** "
                        f"{image_details['brightness_status']}"
                    )

                    st.write(
                        f"**Contrast:** "
                        f"{image_details['contrast']}"
                    )

                    st.write(
                        f"**Contrast Status:** "
                        f"{image_details['contrast_status']}"
                    )

                st.divider()

                if st.button(
                    "🚀 Analyse Image",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner("Analysing image using CNN..."):

                        result = predict_pesticide(img)

                    predicted_class = result["predicted_class"]
                    confidence = result["confidence"]

                    info = PESTICIDE_INFO[predicted_class]

                    st.success("Image analysis completed.")

                    # Main result
                    st.markdown("## Classification Result")

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <h2>{predicted_class.upper()}</h2>
                            <h3>{confidence * 100:.2f}% model score</h3>
                            <p>{info['description']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Score interpretation
                    st.subheader("Model Score Interpretation")

                    st.write(
                        f"**Score category:** "
                        f"{result['confidence_category']}"
                    )

                    st.progress(
                        min(max(confidence, 0.0), 1.0)
                    )

                    if confidence < 0.70:

                        st.warning(
                            "The model has a relatively low top-class "
                            "score. Treat this result as uncertain and "
                            "do not rely on it for a decision."
                        )

                    # Pesticide information
                    st.subheader("Category Information")

                    info_col1, info_col2 = st.columns(2)

                    with info_col1:
                        st.write("**Target group**")
                        st.write(info["target"])

                        st.write("**Description**")
                        st.write(info["description"])

                        st.write("**Examples**")
                        st.write(info["examples"])

                    with info_col2:
                        st.write("**Mode of action**")
                        st.write(info["mode_of_action"])

                        st.write("**Application context**")
                        st.write(info["application"])

                    st.divider()

                    # Top 3 predictions
                    st.subheader("Top-3 Model Predictions")

                    top_df = pd.DataFrame(
                        result["top_predictions"]
                    )

                    st.dataframe(
                        top_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    # Class scores
                    st.subheader("Class-wise Score Distribution")

                    score_df = pd.DataFrame({
                        "Class": CLASS_LABELS,
                        "Score (%)": (
                            result["probabilities"] * 100
                        ).round(2)
                    })

                    score_df = score_df.sort_values(
                        "Score (%)",
                        ascending=False
                    )

                    st.bar_chart(
                        score_df.set_index("Class")
                    )

                    st.divider()

                    # Additional analytical parameters
                    st.subheader("Prediction Analysis")

                    pcol1, pcol2, pcol3 = st.columns(3)

                    with pcol1:
                        st.metric(
                            "Prediction Margin",
                            f"{result['prediction_margin'] * 100:.2f}%"
                        )

                    with pcol2:
                        st.metric(
                            "Entropy",
                            f"{result['entropy']:.4f}"
                        )

                    with pcol3:
                        st.metric(
                            "Normalized Entropy",
                            f"{result['normalized_entropy']:.4f}"
                        )

                    st.caption(
                        "Entropy and prediction margin describe the "
                        "distribution of model scores. They are not "
                        "validated measures of real-world reliability."
                    )

                    st.metric(
                        "Inference Time",
                        f"{result['inference_time'] * 1000:.2f} ms"
                    )

                    # Save result in history
                    timestamp = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

                    history_record = {
                        "Date and Time": timestamp,
                        "Image Name": uploaded_file.name,
                        "Predicted Class": predicted_class,
                        "Top Score (%)": round(confidence * 100, 2),
                        "Prediction Margin (%)": round(
                            result["prediction_margin"] * 100, 2
                        ),
                        "Entropy": round(result["entropy"], 4),
                        "Inference Time (ms)": round(
                            result["inference_time"] * 1000, 2
                        )
                    }

                    st.session_state.prediction_history.append(
                        history_record
                    )

                    # CSV report
                    report_df = pd.DataFrame([history_record])

                    csv_data = report_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Prediction Report",
                        data=csv_data,
                        file_name="AgroBot_Prediction_Report.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    st.divider()

                    st.markdown("### Important Safety Notice")

                    st.warning(
                        """
                        AgroBot performs image classification only.
                        It does not chemically identify a pesticide,
                        diagnose crop diseases, or determine whether a
                        pesticide is suitable for a particular crop.

                        Do not use this prediction to select a chemical,
                        calculate a dose or decide an application method.
                        Always consult an agricultural expert and the
                        current approved product label.
                        """
                    )

            except Exception as e:

                st.error(f"Image analysis failed: {e}")

# =========================================================
# 12. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    st.title("📊 Prediction History")

    history = st.session_state.prediction_history

    if len(history) == 0:

        st.info(
            "No predictions have been recorded in this session."
        )

    else:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_history = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Complete History",
            data=csv_history,
            file_name="AgroBot_Prediction_History.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.rerun()

# =========================================================
# 13. MODEL INFORMATION
# =========================================================

elif page == "Model Information":

    st.title("🧠 Model Information")

    if MODEL_LOADED:

        st.success("CNN model loaded successfully.")

        st.markdown("### Model Configuration")

        st.write(f"**Model file:** `{MODEL_PATH}`")
        st.write("**Framework:** TensorFlow / Keras")
        st.write("**Architecture:** Convolutional Neural Network")
        st.write(f"**Input dimensions:** {IMAGE_SIZE}")
        st.write(f"**Output classes:** {len(CLASS_LABELS)}")

        st.markdown("### Configured Classification Classes")

        for index, label in enumerate(CLASS_LABELS, start=1):
            st.write(f"{index}. {label}")

        st.divider()

        st.markdown("### Model Architecture Summary")

        summary_lines = []

        model.summary(
            print_fn=lambda line: summary_lines.append(line)
        )

        st.code(
            "\n".join(summary_lines),
            language="text"
        )

        try:
            total_params = model.count_params()

            st.metric(
                "Total Model Parameters",
                f"{total_params:,}"
            )

        except Exception:
            st.info("Model parameter count is unavailable.")

    else:

        st.error("Model is unavailable.")
        st.code(MODEL_ERROR)

# =========================================================
# 14. ABOUT PAGE
# =========================================================

elif page == "About AgroBot":

    st.title("🌿 About AgroBot")

    st.markdown("""
    **AgroBot** is an AI-based image classification application
    developed to demonstrate the application of deep learning
    in agricultural image analysis.

    ### Core Technology

    - Python
    - TensorFlow
    - Keras
    - Convolutional Neural Network (CNN)
    - Streamlit
    - NumPy
    - Pandas
    - Pillow

    ### Application Features

    1. Image preprocessing
    2. CNN-based classification
    3. Top-3 class predictions
    4. Model score analysis
    5. Image characteristic analysis
    6. Prediction report generation

    ### Developer

    **Jaydish Kennedy**

    AI-Based Plant Biology and Agricultural Technology Research
    """)

    st.divider()

    st.caption(
        "AgroBot | AI for Agricultural Research"
    )

# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        <p>🌱 AgroBot | AI-Based Agricultural Image Classification</p>
        <p>Developed by Jaydish Kennedy</p>
    </div>
    """,
    unsafe_allow_html=True
)
