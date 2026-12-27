
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Page configuration
st.set_page_config(
    page_title="Heart Blockage Detection",
    page_icon="❤️",
    layout="centered"
)

# App title
st.title("❤️ Heart Blockage Detection")
st.write("Upload an angiogram image for model classification.")

# Load trained CNN model
@st.cache_resource
def load_cnn_model():
    return load_model("heart_blockage_model.keras")

try:
    model = load_cnn_model()
    st.success("CNN model loaded successfully!")

except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(image, caption="Uploaded Image", width=300)

    # Preprocess image exactly like the notebook
    image = image.resize((100, 100))

    image_array = np.array(image, dtype=np.float32)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    if st.button("Predict"):

        prediction = model.predict(image_array, verbose=0)

        probability = float(prediction[0][0])

        predicted_label = 1 if probability > 0.5 else 0

        st.subheader("Prediction Result")

        if predicted_label == 1:
            st.error("Model classification: Blocked")
            st.write(
                f"Model output probability: {probability:.2%}"
            )

        else:
            st.success("Model classification: Non-blocked")
            st.write(
                f"Model output probability: {(1-probability):.2%}"
            )

st.warning(
    "Educational project only. This AI model is not "
    "clinically validated and cannot diagnose heart disease."
)
