import tensorflow as tf
import numpy as np
from PIL import Image
import os

MODEL_PATH = "baseline_cnn_glaucoma.keras"

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)


def predict_glaucoma(image_path):

    # Check image exists
    if not os.path.exists(image_path):
        print("Image not found:", image_path)
        return

    # Load and resize image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    # Convert to NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Normalize
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Prediction
    prediction = model.predict(image_array, verbose=0)[0][0]

    print("\nPrediction probability:", prediction)

    if prediction >= 0.5:
        print("RESULT: GLAUCOMA DETECTED")
    else:
        print("RESULT: GLAUCOMA NOT DETECTED")


# Test image
image_path = input("\nEnter retinal image path: ")

predict_glaucoma(image_path)