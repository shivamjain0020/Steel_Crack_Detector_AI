import tensorflow as tf
import numpy as np
from PIL import Image
import gradio as gr

# Load the trained model
model = tf.keras.models.load_model("synthetic_steel_crack_model.h5")

IMG_SIZE = (224,224)

CLASS_NAMES = ["No Crack", "Crack Detected"]

def predict(image):
    # Convert image
    img = Image.fromarray(image).resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        return CLASS_NAMES[1], float(prediction)
    else:
        return CLASS_NAMES[0], float(prediction)

# Gradio UI
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy"),
    outputs=["text", "number"],
    title="Steel Crack Detection",
    description="Upload an image of steel to detect cracks."
)

interface.launch()
