# Spam Detector

A small Python project that checks whether a text message looks like spam,
using TF-IDF and Naive Bayes (scikit-learn).

## Features
- Desktop app (Tkinter) with a spam score bar
- Save your own examples and retrain instantly
- Import CSV, Kaggle `spam.csv` or UCI `SMSSpamCollection` files
- Command-line version
- Optional WhatsApp bot through the Twilio Sandbox

## Setup
```
python -m pip install -r requirements.txt
```

## Usage
Desktop app:
```
python spam_detector_app.py
```
Click **Import dataset** and choose `messages.csv` to add practice data.

Command line:
```
python spam_detector.py messages.csv
```

## WhatsApp bot (testing only)
1. Run `ngrok http 5000`.
2. In the Twilio WhatsApp Sandbox settings, set "When a message comes in"
   to your ngrok HTTPS address ending in `/` (method POST).
3. In PowerShell:
```
$env:TWILIO_AUTH_TOKEN="your-token"
$env:PUBLIC_URL="https://your-ngrok-address/"
python whatsapp_bot.py
```
Never commit your token.

## Limitations
`messages.csv` is synthetic, template-generated data, so results on real
messages may be much worse. A low spam score does not mean a message is safe.
