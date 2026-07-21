from flask import Flask, render_template, request, jsonify
import io, os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
import requests
import uuid # Used for generating unique session IDs

# ====== CONFIGURE THESE ======
# NOTE: Replace these with your actual token and chat ID to enable Telegram alerts.
TELEGRAM_BOT_TOKEN = "8287359071:AAFZJfCIU7Z2bjwZesI9IBLJQMBBGPpZjVw"
TELEGRAM_CHAT_ID = "2054645074"
# ==============================

# FIX: Changed 'name' to the required special variable '__name__'
app = Flask(__name__)
model_path = 'models/drowsy_model.h5'
model = None

# --- Model Loading ---
# This structure ensures the app can run even if the model hasn't been trained yet.
try:
    if os.path.exists(model_path):
        # Suppress TensorFlow warnings about CUDNN initialization
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        model = tf.keras.models.load_model(model_path)
        print('✅ Loaded model:', model_path)
    else:
        print('⚠️ Warning: model not found at', model_path, ' - run train.py to create it.')
except Exception as e:
    print(f'❌ Error loading model: {e}')
    model = None

# Session persistence for tracking consecutive drowsy frames
session_counts = {}

def send_telegram_message(message):
    """Send a message to Telegram bot."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID or TELEGRAM_BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        print(f"⚠️ Telegram bot not configured. Would send: {message}")
        return False
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        r = requests.post(url, data=payload)
        if r.status_code == 200:
            print("📩 Telegram message sent successfully.")
            return True
        else:
            print("❌ Failed to send Telegram message (HTTP Error):", r.text)
            return False
    except Exception as e:
        print("❌ Telegram error during API call:", e)
        return False

def preprocess_image(pil_img):
    """
    Converts a PIL image to a normalized array for model prediction.
    Assumes the model expects a 96x96 RGB image.
    """
    # Ensure image is in RGB format and resized
    img = pil_img.convert('RGB').resize((96, 96))
    # Convert to array and normalize
    arr = img_to_array(img) / 255.0
    # Add batch dimension
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route('/')
def index():
    """Renders the client interface."""
    # Generate a new session ID for the client
    session_id = str(uuid.uuid4())
    return render_template('index.html', session_id=session_id)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles snapshot upload and runs the drowsiness prediction model."""
    global session_counts

    data = request.files.get('image')
    session_id = request.form.get('session_id', 'default')

    if not data:
        return jsonify({'error': 'No image file received.'}), 400
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 500

    try:
        # 1. Image Processing
        img = Image.open(io.BytesIO(data.read()))
        x = preprocess_image(img)

        # 2. Prediction
        pred = float(model.predict(x)[0][0])  # Sigmoid output 0..1 (0=Alert, 1=Drowsy)

        # 3. Session State Management
        counts = session_counts.get(session_id, {
            'drowsy': 0, 'alert': 0, 'alert_status': False, 'history': []
        })

        # Update prediction history (last 5 frames)
        counts['history'].append(pred)
        if len(counts['history']) > 5:
            counts['history'].pop(0)

        # Calculate moving average prediction
        avg_pred = sum(counts['history']) / len(counts['history'])

        # 4. Drowsiness Logic
        threshold = 0.5
        is_drowsy = avg_pred >= threshold

        if is_drowsy:
            counts['drowsy'] += 1
            counts['alert'] = 0
        else:
            counts['alert'] += 1
            counts['drowsy'] = 0

        # 5. Alert Triggering (Telegram)
        # Trigger alert after 5 consecutive drowsy frames and if not already alerted
        if counts['drowsy'] >= 5 and not counts.get('alert_status', False):
            msg = f"🚨 Drowsiness Alert! Session ID: {session_id} has shown Drowsy status for {counts['drowsy']} consecutive frames (Avg Prob: {avg_pred:.3f})."
            send_telegram_message(msg)
            counts['alert_status'] = True
        elif counts['alert'] >= 5 and counts.get('alert_status', False):
            # Reset alert status after 5 consecutive alert frames
            counts['alert_status'] = False

        session_counts[session_id] = counts

        status = 'Drowsy' if is_drowsy else 'Alert'
        print(f"📷 Session {session_id} - Pred: {pred:.3f}, Avg: {avg_pred:.3f}, Status: {status}, Drowsy Frames: {counts['drowsy']}")

        return jsonify({
            'status': status,
            'probability': pred,
            'avg_prob': avg_pred,
            'drowsy_frames': counts['drowsy'],
            'alert_sent': counts['alert_status']
        })
    except Exception as e:
        print(f"❌ An error occurred during prediction: {e}")
        return jsonify({'error': f'Internal server error: {e}'}), 500

if __name__ == '__main__':
    # Flask is typically run via 'flask run' in production, but debug=True is fine for local testing.
    app.run(debug=True)