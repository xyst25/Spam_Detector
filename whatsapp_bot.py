"""WhatsApp spam checker using Twilio. Keep this next to spam_detector_app.py."""
import base64
import hashlib
import hmac
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl
from xml.sax.saxutils import escape

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from spam_detector_app import DATA_FILE, HAM, SPAM, clean, prepare, read_dataset

TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "")  # exactly as entered in Twilio
PORT = int(os.environ.get("PORT", "5000"))

HELP = ("Forward or paste a message and I will check whether it looks like spam. "
        "I can only read text, and I can be wrong.")


def build_model():
    data = {clean(t): "spam" for t in SPAM}
    data.update({clean(t): "ham" for t in HAM})
    if DATA_FILE.exists():
        data.update(read_dataset(DATA_FILE))
    model = make_pipeline(TfidfVectorizer(preprocessor=prepare, ngram_range=(1, 2)),
                          MultinomialNB(alpha=0.5))
    print(f"Trained on {len(data):,} messages.")
    return model.fit(list(data), list(data.values()))


MODEL = build_model()


def reply_for(message):
    if message.strip().lower() in ("", "hi", "hello", "help"):
        return HELP
    score = MODEL.predict_proba([message])[0][list(MODEL.classes_).index("spam")]
    if score >= 0.5:
        return (f"⚠️ Likely spam (score {score:.0%}).\n"
                "Do not click links, pay money or share any OTP.")
    return (f"No strong signs of spam (score {score:.0%}).\n"
            "This is not a guarantee. Never share an OTP or PIN.")


def valid_signature(params, signature):
    """Confirm the request really came from Twilio."""
    data = PUBLIC_URL + "".join(k + params[k] for k in sorted(params))
    digest = hmac.new(TOKEN.encode(), data.encode(), hashlib.sha1).digest()
    return hmac.compare_digest(base64.b64encode(digest), signature.encode())


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if length > 100_000:
            self.send_error(413)
            return
        params = dict(parse_qsl(self.rfile.read(length).decode(), keep_blank_values=True))
        if not valid_signature(params, self.headers.get("X-Twilio-Signature", "")):
            self.send_error(403)
            return
        text = escape(reply_for(params.get("Body", "")))
        body = f"<Response><Message>{text}</Message></Response>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/xml; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    if not TOKEN or not PUBLIC_URL:
        raise SystemExit("Set TWILIO_AUTH_TOKEN and PUBLIC_URL first.")
    print(f"WhatsApp bot running on port {PORT}. Press Ctrl+C to stop.")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
