# Drowsy Detection Web App (Worker Monitoring)
**What this package contains**
- A Flask web app (`app.py`) which serves a webpage that accesses the laptop camera and sends snapshots to the server for behaviour prediction.
- A training script (`train.py`) to train a simple CNN on your dataset (binary classification: drowsy vs non-drowsy).
- Front-end files (`templates/index.html`) that provide Start/Stop detection and show behavior status.
- A `requirements.txt` listing Python packages used.
- `run.bat` for single-click start on Windows.
- A `dataset/` folder skeleton with `positive/` and `negative/` directories (place your images here).
- `README_INSTRUCTIONS.txt` with step-by-step usage and notes (Twilio setup, model training).

**Important**
- This package does NOT include your real dataset or a pre-trained model. Put your images in `dataset/positive` (drowsy/fatigue) and `dataset/negative` (non-drowsy).
- After putting images, run `python train.py` to train and produce `models/drowsy_model.h5`.
- Configure Twilio credentials or SMS method in `app.py` (search for TWILIO).

**How detection flow works**
1. User opens the webpage and allows camera access.
2. Click "Start Detection" — the browser sends snapshots every ~1 second to the server.
3. The server preprocesses the image, runs the model, returns status (Drowsy / Alert).
4. If drowsy is detected (configurable threshold and persistence), server sends SMS to configured registered number(s).
5. Click "Stop Detection" to stop sending frames.

See `README_INSTRUCTIONS.txt` for full steps.
