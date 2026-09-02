import streamlit as st 
from PIL import Image
import os
import tensorflow as tf
import numpy as np


st.set_page_config("Cat vs Dog Classifier")
st.title("Cat vs Dog Classifier")

@st.cache_resource
def load_resources():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "classifier.keras")
    classes_path = os.path.join(base_dir, "classes.txt")

    model = tf.keras.models.load_model(model_path)

    with open(classes_path, "r") as f:
        class_names = [line.strip() for line in f.readlines() if line.strip()]

    return model, class_names

try:
    model, class_names = load_resources()
except Exception as e:
    st.error(f"Error loading model or class files: {e}")
    st.stop()

def predict(image_data):
    image = image_data.convert("RGB")
    image_resized = image.resize((256, 256))
    
    img_array = np.array(image_resized, dtype=np.float32) / 255.0
    img_tensor = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_tensor)

    if predictions.shape[-1] == 1:
        prob = float(predictions[0][0])
        pred_idx = 1 if prob >= 0.5 else 0
        confidence = prob if pred_idx == 1 else (1.0 - prob)
    else:
        pred_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][pred_idx])

    return class_names[pred_idx], confidence * 100

uploaded_file=st.file_uploader("Choose an image",type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image Preview", width=350)

    if st.button("Classify Image"):
        with st.spinner("Analyzing image..."):
            label, confidence = predict(image)

        st.success(f"**Prediction:** {label}")
        st.info(f"**Confidence Score:** {confidence:.2f}%")
