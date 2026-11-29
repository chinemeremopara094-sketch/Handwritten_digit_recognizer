import numpy as np
from PIL import Image
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="✍️")
st.title("Handwritten Digit Recognizer")
st.write("Upload a handwritten digit image (0–9) to see the CNN prediction.")


@st.cache_resource
def load_cnn():
    return keras.models.load_model("digit_recognizer.keras")


model = load_cnn()
uploaded = st.file_uploader("Choose a digit image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    pil_img = Image.open(uploaded).convert("L").resize((28, 28))
    arr = np.asarray(pil_img, dtype="float32") / 255.0

    if arr.mean() > 0.5:
        arr = 1.0 - arr

    inp = arr[np.newaxis, ..., np.newaxis]
    probs = model.predict(inp, verbose=0)[0]
    pred_digit = int(np.argmax(probs))

    st.image(pil_img, caption="Preprocessed 28x28 Input", width=140)
    st.subheader(f"Predicted Digit: {pred_digit} ({probs[pred_digit] * 100:.2f}% confidence)")
    st.bar_chart({str(i): float(probs[i]) for i in range(10)})
