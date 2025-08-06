import os
import cv2
import numpy as np
import tensorflow as tf
from django.core.files.storage import FileSystemStorage
from django.shortcuts import render

# Constants
IMG_HEIGHT = 155
IMG_WIDTH = 220

# 🔧 Add this missing function
def euclidean_distance(vectors):
    x, y = vectors
    sum_square = tf.reduce_sum(tf.square(x - y), axis=1, keepdims=True)
    return tf.sqrt(tf.maximum(sum_square, tf.keras.backend.epsilon()))

# ✅ Load model with custom_objects
MODEL_PATH = os.path.join('forgery', 'siamese_signature_model.h5')
siamese_model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'euclidean_distance': euclidean_distance})

# Function to preprocess signature image
def preprocess_signature(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    img = np.reshape(img, (1, IMG_HEIGHT, IMG_WIDTH, 1))
    return img

# Main view
def home(request):
    if request.method == "POST" and request.FILES.get('original_signature') and request.FILES.get('cheque_signature'):
        fs = FileSystemStorage()

        # Save uploaded signature files
        original_file = fs.save(request.FILES['original_signature'].name, request.FILES['original_signature'])
        cheque_file = fs.save(request.FILES['cheque_signature'].name, request.FILES['cheque_signature'])

        original_path = os.path.join(fs.location, original_file)
        cheque_path = os.path.join(fs.location, cheque_file)

        try:
            # Preprocess both images
            original_img = preprocess_signature(original_path)
            cheque_img = preprocess_signature(cheque_path)

            # Predict similarity score
            similarity_score = siamese_model.predict([original_img, cheque_img])[0][0]
            similarity_percent = round(similarity_score * 100, 2)

            # Verdict logic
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
