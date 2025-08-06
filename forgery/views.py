import os
import cv2
import numpy as np
import tensorflow as tf
from django.core.files.storage import FileSystemStorage
from django.shortcuts import render

# Constants
IMG_HEIGHT = 155
IMG_WIDTH = 220
MODEL_PATH = os.path.join('forgery', 'siamese_signature_model.h5')

# 🔧 Distance function used in model
def euclidean_distance(vectors):
    x, y = vectors
    sum_square = tf.reduce_sum(tf.square(x - y), axis=1, keepdims=True)
    return tf.sqrt(tf.maximum(sum_square, tf.keras.backend.epsilon()))

# ✅ Rebuild the Siamese model (same as used during training)
def build_siamese_model():
    input_shape = (IMG_HEIGHT, IMG_WIDTH, 1)
    
    input_1 = tf.keras.layers.Input(shape=input_shape)
    input_2 = tf.keras.layers.Input(shape=input_shape)

    base_model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, (10, 10), activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, (7, 7), activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, (4, 4), activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(256, (4, 4), activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(4096, activation='sigmoid')
    ])

    encoded_1 = base_model(input_1)
    encoded_2 = base_model(input_2)

    L1_layer = tf.keras.layers.Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))
    L1_distance = L1_layer([encoded_1, encoded_2])
    output_layer = tf.keras.layers.Dense(1, activation="sigmoid")(L1_distance)

    model = tf.keras.models.Model(inputs=[input_1, input_2], outputs=output_layer)
    return model

# ✅ Load model weights safely
siamese_model = build_siamese_model()
siamese_model.load_weights(MODEL_PATH)

# 🧼 Image preprocessing
def preprocess_signature(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    img = np.reshape(img, (1, IMG_HEIGHT, IMG_WIDTH, 1))
    return img

# 🏠 Main view
def home(request):
    if request.method == "POST" and request.FILES.get('original_signature') and request.FILES.get('cheque_signature'):
        fs = FileSystemStorage()

        # Save uploaded files
        original_file = fs.save(request.FILES['original_signature'].name, request.FILES['original_signature'])
        cheque_file = fs.save(request.FILES['cheque_signature'].name, request.FILES['cheque_signature'])

        original_path = os.path.join(fs.location, original_file)
        cheque_path = os.path.join(fs.location, cheque_file)

        try:
            # Preprocess images
            original_img = preprocess_signature(original_path)
            cheque_img = preprocess_signature(cheque_path)

            # Predict similarity
            similarity_score = siamese_model.predict([original_img, cheque_img])[0][0]
            similarity_percent = round(similarity_score * 100, 2)

            # Final result
            if similarity_score > 0.75:
                result = "✅ Real Signature"
            elif similarity_score > 0.5:
                result = "⚠️ Possibly Forged"
            else:
                result = "❌ Forged Signature"

            return render(request, "home.html", {
                "similarity": similarity_percent,
                "final_result": result,
                "original_preview": fs.url(original_file),
                "cheque_preview": fs.url(cheque_file)
            })

        except Exception as e:
            return render(request, "home.html", {"error": f"Error during comparison: {str(e)}"})

    return render(request, "home.html")


