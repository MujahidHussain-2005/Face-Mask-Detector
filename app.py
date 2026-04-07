import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Page config
st.set_page_config(page_title="Face Mask Detector", layout="centered")
st.title("😷 Real-Time Face Mask Detection")

# Load model
@st.cache_resource
def get_model():
    return load_model('model.keras')

model = get_model()

# UI Elements
run = st.checkbox('Start Camera')
FRAME_WINDOW = st.image([]) # This holds the video frame

camera = cv2.VideoCapture(0)

while run:
    ret, frame = camera.read()
    if not ret:
        st.error("Failed to access camera.")
        break

    # Process frame for prediction
    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.reshape(img, (1, 224, 224, 3))
    
    # Prediction logic
    pred = model.predict(img)
    if pred > 0.5:
        label = 'No Mask'
        color = (0, 0, 255) # Red for No Mask
    else:
        label = 'Mask'
        color = (0, 255, 0) # Green for Mask

    # Draw on the frame (OpenCV uses BGR, but we convert to RGB for Streamlit)
    cv2.putText(frame, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Update the Streamlit image widget
    FRAME_WINDOW.image(frame)

else:
    st.write("Camera is currently off. Check the box above to start.")
    camera.release()
