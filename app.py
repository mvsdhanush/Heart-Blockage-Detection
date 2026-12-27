
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CardioAI | Heart Detection",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- PREMIUM CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #071321, #0c2031, #102c3b);
    color: #f1f5f9;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #102d42, #123e4c);
    border: 1px solid #24566a;
    border-radius: 24px;
    padding: 45px 35px;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 12px;
}

.hero p {
    color: #b7d0db;
    font-size: 16px;
    line-height: 1.7;
}

.tag {
    color: #5eead4;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section {
    color: #5eead4;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 10px;
}

.panel {
    background: #102536;
    border: 1px solid #24485c;
    border-radius: 20px;
    padding: 25px;
    min-height: 170px;
}

.panel h3 {
    color: #ffffff;
    font-size: 19px;
}

.panel p {
    color: #a9bdca;
    font-size: 14px;
    line-height: 1.7;
}

.result {
    background: #102b3b;
    border: 1px solid #286176;
    border-radius: 20px;
    padding: 28px;
    margin-top: 20px;
}

.stButton > button {
    background: linear-gradient(90deg, #0d9488, #14b8a6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px 25px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0f766e, #0d9488);
    border: none;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #102536;
    border: 1px dashed #3b7185;
    border-radius: 16px;
    padding: 18px;
}

.footer {
    text-align: center;
    color: #7894a5;
    font-size: 12px;
    padding: 35px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_cnn_model():
    return load_model("heart_blockage_model.keras")

try:
    model = load_cnn_model()
    model_status = True
except Exception as e:
    model_status = False
    st.error(f"Model loading failed: {e}")


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <div class="tag">AI POWERED HEALTHCARE TECHNOLOGY</div>
    <h1>CardioAI ❤️</h1>
    <p>
        Intelligent coronary angiogram image classification.
        Upload an angiogram image and explore your CNN model's
        prediction in a modern AI-powered interface.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- FEATURE CARDS ----------------

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="panel">
        <h3>01 | AI Analysis</h3>
        <p>Uses a trained convolutional neural network to analyse uploaded images.</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="panel">
        <h3>02 | Image Processing</h3>
        <p>Automatically resizes images and prepares them for model prediction.</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="panel">
        <h3>03 | Prediction</h3>
        <p>Displays the model's predicted class and corresponding output score.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- UPLOAD SECTION ----------------

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section">ANGIOGRAM ANALYSIS</div>',
            unsafe_allow_html=True)

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown("### Upload your angiogram")
    st.write("Choose a JPG, JPEG or PNG image.")

    uploaded_file = st.file_uploader(
        "Upload coronary angiogram",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Angiogram",
            width="stretch"
        )

with right:

    st.markdown("### Prediction dashboard")

    if not model_status:
        st.warning("The trained model could not be loaded.")

    elif uploaded_file is None:
        st.info("Your prediction result will appear here after uploading an image.")

    else:
        st.markdown("""
        <div class="panel">
            <h3>Image successfully uploaded</h3>
            <p>Your image is ready for CNN classification.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("RUN AI PREDICTION"):

            with st.spinner("Analysing angiogram image..."):

                processed_image = image.resize((100, 100))

                image_array = np.array(
                    processed_image,
                    dtype=np.float32
                )

                image_array = image_array / 255.0

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                prediction = model.predict(
                    image_array,
                    verbose=0
                )

                probability = float(prediction[0][0])

                predicted_label = 1 if probability > 0.5 else 0

            st.markdown('<div class="result">',
                        unsafe_allow_html=True)

            st.markdown("### AI Prediction Result")

            if predicted_label == 1:

                st.error("Model classification: Heart Blockage")

                st.metric(
                    "Model output score",
                    f"{probability * 100:.2f}%"
                )

            else:

                st.success("Model classification: Non-blocked")

                st.metric(
                    "Model output score",
                    f"{(1 - probability) * 100:.2f}%"
                )

            st.markdown('</div>', unsafe_allow_html=True)


# ---------------- DISCLAIMER ----------------

st.markdown("<br>", unsafe_allow_html=True)

st.warning(
    "Medical Disclaimer: This is an educational AI project. "
    "The model is not clinically validated and cannot diagnose "
    "or rule out coronary artery disease. Consult a qualified "
    "cardiologist for medical interpretation."
)

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    CARDIOAI | HEART BLOCKAGE DETECTION PROJECT<br>
    Powered by Convolutional Neural Networks
</div>
""", unsafe_allow_html=True)
