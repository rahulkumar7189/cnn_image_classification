import os
import sys
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# Load Pre-trained MobileNetV2 Model
# This model is trained on ImageNet (1000 classes)
try:
    model = MobileNetV2(weights='imagenet')
    print("MobileNetV2 model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/', methods=['GET'])
def index():
    return '''
    <!doctype html>
    <title>Universal Image Classifier</title>
    <h1>Universal Image Classifier (MobileNetV2)</h1>
    <p>Upload an image to classify it into one of 1000 categories.</p>
    <form method=post enctype=multipart/form-data action="/predict">
      <input type=file name=file>
      <input type=submit value=Upload>
    </form>
    '''

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return jsonify({'message': 'Send a POST request with an image file to this endpoint to get a prediction.'})

    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    try:
        # Save temp file to process
        temp_path = 'temp_image.png'
        file.save(temp_path)
        
        # Preprocess for MobileNetV2
        # Target size for MobileNetV2 is 224x224
        img = image.load_img(temp_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Predict
        predictions = model.predict(img_array)
        
        # Decode predictions (returns top 3 by default)
        decoded_predictions = decode_predictions(predictions, top=3)[0]
        
        # Format results
        results = []
        for i, (imagenet_id, label, score) in enumerate(decoded_predictions):
            results.append({
                'rank': i + 1,
                'label': label,
                'confidence': float(score)
            })
        
        # Cleanup
        os.remove(temp_path)
        
        return jsonify({
            'predictions': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
