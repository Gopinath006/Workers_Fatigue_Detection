Drowsy Detection Web App — Instructions
--------------------------------------
1) Install Python 3.8+ and create a virtual environment:
   python -m venv venv
   venv\Scripts\activate   (Windows) or source venv/bin/activate (mac/linux)
   pip install -r requirements.txt

2) Prepare dataset:
   - Put drowsy/fatigue images in dataset/positive/
   - Put non-drowsy images in dataset/negative/
   - Recommended: balanced dataset, images roughly similar resolution.
   - Example structure:
     dataset/
       positive/
         img1.jpg
         img2.jpg
       negative/
         imgA.jpg
         imgB.jpg

3) Train model:
   python train.py
   - Trained model will be saved as models/drowsy_model.h5
   - Modify hyperparameters in train.py as needed.

4) Configure SMS (Twilio example):
   - Sign up at Twilio and get ACCOUNT_SID, AUTH_TOKEN, and a Twilio phone number.
   - Edit the top of app.py and assign TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, REGISTERED_NUMBER.
   - Alternatively replace send_sms() function with another service.

5) Run app (Windows single-click):
   Double-click run.bat (or run: python app.py)
   Open browser at http://127.0.0.1:5000

6) Use:
   - Click "Start Detection" to begin.
   - The page will show "Status: Alert" or "Status: Drowsy".
   - The server will send SMS when drowsiness is detected persistently (default: 3 consecutive drowsy frames).
   - Click "Stop Detection" when done.

Notes & Caveats:
- This is a sample skeleton intended for educational purposes.
- Accuracy depends on dataset quality and training.
- Real-world deployment should include privacy, consent, and security considerations.
