import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Crop Disease Detector",
    page_icon="🌿",
    layout="centered"
)

# Define your target class labels matching your dataset folder structure
CLASS_NAMES = [
    "Pepper_bell___Bacterial_spot",
    "Pepper_bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
]

IMG_SIZE = (224, 224)  # Standard input size for EfficientNetB0

@st.cache_resource
def load_trained_model():
    """Loads and caches the model to avoid reloading on every interaction."""
    return tf.keras.models.load_model("model/crop_disease_model_final.keras")

try:
    model = load_trained_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.title("🌿 Crop Disease Diagnostic Tool")
st.write("Upload one or multiple leaf images to identify potential diseases.")

# Multi-file uploader
uploaded_files = st.file_uploader(
    "Choose leaf images...", 
    type=["jpg", "jpeg", "png"], 
    accept_multiple_files=True
)

if uploaded_files:
    st.write(f"**Total images uploaded:** {len(uploaded_files)}")
    
    # Grid layout for multi-image display
    cols = st.columns(min(len(uploaded_files), 3))
    
    for idx, uploaded_file in enumerate(uploaded_files):
        # Display image in grid columns
        col = cols[idx % 3]
        
        image = Image.open(uploaded_file).convert("RGB")
        col.image(image, caption=uploaded_file.name, use_container_width=True)
        
        # Preprocess image
        img_resized = image.resize(IMG_SIZE)
        img_array = tf.keras.utils.img_to_array(img_resized)
        img_batch = np.expand_dims(img_array, axis=0) # Add batch dimension
        
        # Run inference
        predictions = model.predict(img_batch, verbose=0)
        
        # If output is raw logits/probabilities
        if predictions.shape[-1] > 1:
            score = tf.nn.softmax(predictions[0]) if not np.isclose(np.sum(predictions[0]), 1.0, atol=1e-2) else predictions[0]
            predicted_class = CLASS_NAMES[np.argmax(score)]
            confidence = 100 * np.max(score)
        else:
            # Binary fallback
            confidence = float(predictions[0][0])
            predicted_class = CLASS_NAMES[int(confidence > 0.5)]
            confidence = confidence if confidence > 0.5 else 1 - confidence
            confidence *= 100

        # Display results below image
        formatted_label = predicted_class.replace("___", " - ").replace("_", " ")
        col.success(f"**Prediction:** {formatted_label}")
        col.info(f"**Confidence:** {confidence:.2f}%")
        col.markdown("---")