
import streamlit as st
from ultralytics import YOLO
from PIL import Image

# Load your YOLOv8 model
@st.cache_resource
def load_model():
    model = YOLO("brain_tumor_detection_model.pt")
    return model

model = load_model()

# Streamlit UI
st.set_page_config(page_title="Brain Tumor Detector", page_icon="🧠", layout="centered")

st.title("🧠 Brain Tumor Detection")
st.write("Upload an MRI scan to detect whether a brain tumor is present.")

# File uploader
uploaded_file = st.file_uploader("Upload an MRI image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Run YOLO prediction
    with st.spinner("Analyzing..."):
        results = model.predict(image, conf=0.5)

    # Show results with bounding boxes
    st.subheader("🔍 Detection Result")
    res_plotted = results[0].plot()  # numpy array with detections drawn
    st.image(res_plotted, caption="Tumor Detection", use_column_width=True)

    # Show simple text result
    if len(results[0].boxes) > 0:
        st.error("⚠ Tumor detected!")
    else:
        st.success("✅ No tumor detected.")