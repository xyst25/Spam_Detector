import csv
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

SPAM = [
    "Congratulations! You have won a free iPhone, click here to claim",
    "URGENT: your bank account is blocked, verify your KYC now",
    "Win cash prizes worth 50000, reply YES to enter",
    "Get a loan approved instantly with no documents, apply now",
    "You are selected for a lucky draw, send your OTP to claim",
    "Limited offer! Buy one get one free, click the link today",
    "Earn 5000 daily working from home, join now",
    "Your electricity will be disconnected tonight, call this number",
    "Claim your free recharge before it expires",
    "Double your money in 7 days with guaranteed returns",
    "Dear customer, your reward points expire today, redeem now",
    "Free entry in our weekly contest, text WIN to join",
]

HAM = [
    "Are we still meeting for lunch tomorrow?",
    "I will reach home by 8, keep dinner ready",
    "Can you send me the notes from today's class?",
    "Happy birthday! Have a wonderful year ahead",
    "The meeting has been moved to 3 pm",
    "Please call me when you are free",
    "I got my bike serviced today, it runs well now",
    "Don't forget to bring your ID card",
    "Thanks for your help with the project",
    "Mom asked if you want tea",
    "Your package was left with the security guard",
    "Let's watch the match together on Sunday",
]


BG, CARD, NAVY = "#f1f5f9", "#ffffff", "#0f172a"
TEXT, MUTED, BORDER = "#1e293b", "#64748b", "#cbd5e1"
BLUE, RED, GREEN = "#2563eb", "#dc2626", "#16a34a"
FONT = "Segoe UI"


DATA_FILE = Path(__file__).with_name("training_data.csv")


def clean(text):
    """Hide email addresses, links, phone numbers, OTPs and account numbers."""
    text = re.sub(r"\S+@\S+\.\w+", "emailaddress", text)
    text = re.sub(r"(https?://|www\.)\S+", "weblink", text, flags=re.I)
    text = re.sub(r"\+?\d(?:[ -]?\d){9,}", "longnumber", text)
    return re.sub(r"\d{4,}", "number", text).strip()


def prepare(text):
    return clean(text).lower()


def read_dataset(path):
    """Read a label,text CSV, the Kaggle spam.csv or the UCI SMSSpamCollection."""
    raw = Path(path).read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("latin-1")
    lines = content.splitlines()
    if lines and lines[0].lower().startswith(("ham\t", "spam\t")):  # UCI
        rows = [line.split("\t", 1) for line in lines if "\t" in line]
    else:
        rows = list(csv.reader(content.splitlines(keepends=True)))
        header = [h.strip().lower() for h in rows[0]] if rows else []
        for label_name, text_name in (("label", "text"), ("v1", "v2")):
            if label_name in header and text_name in header:
                i, j = header.index(label_name), header.index(text_name)
                rows = [[r[i], r[j]] for r in rows[1:] if len(r) > max(i, j)]
                break
        else:
            raise ValueError("Expected columns named label and text.")
    data = {}
    for label, text in rows:
        label, text = label.strip().lower(), clean(text)
        if label in ("spam", "ham") and text:
            data[text] = label
    if not data:
        raise ValueError("No rows labelled spam or ham were found.")
    return data


class SpamDetectorApp:
    def __init__(self, root):
        self.root = root
        root.title("Spam Detector")
        root.geometry("720x680")
        root.minsize(640, 640)
        root.configure(bg=BG)
        self.saved = {}  # your examples and imported messages
        if DATA_FILE.exists():
            try:
                self.saved = read_dataset(DATA_FILE)
            except Exception as error:
                messagebox.showwarning("Spam Detector",
                                       f"Could not read {DATA_FILE.name}: {error}")
        self.train()

        header = tk.Frame(root, bg=NAVY, padx=28, pady=18)
        header.pack(fill="x")
        tk.Label(header, text="Spam Detector", font=(FONT, 20, "bold"),
                 bg=NAVY, fg="white").pack(anchor="w")
        tk.Label(header, text="Check whether a message looks like spam",
                 font=(FONT, 10), bg=NAVY, fg="#94a3b8").pack(anchor="w")

        body = tk.Frame(root, bg=BG, padx=28, pady=20)
        body.pack(fill="both", expand=True)

        tk.Label(body, text="Message", font=(FONT, 11, "bold"),
                 bg=BG, fg=TEXT).pack(anchor="w", pady=(0, 6))
        self.entry = tk.Text(body, height=6, wrap="word", font=(FONT, 11),
                             bg=CARD, fg=TEXT, relief="flat", padx=12, pady=10,
                             highlightthickness=1, highlightbackground=BORDER,
                             highlightcolor=BLUE, insertbackground=TEXT)
        self.entry.pack(fill="both", expand=True)
        self.entry.bind("<Control-Return>", self.check)
        self.entry.focus()

        buttons = tk.Frame(body, bg=BG)
        buttons.pack(fill="x", pady=14)
        self.button(buttons, "Check message", self.check, BLUE, "white").pack(side="left")
        self.button(buttons, "Clear", self.clear, "#e2e8f0", TEXT).pack(side="left", padx=10)
        self.button(buttons, "Import dataset", self.load, "#e2e8f0", TEXT).pack(side="right")

        teach = tk.Frame(body, bg=BG)
        teach.pack(fill="x", pady=(0, 14))
        tk.Label(teach, text="Teach it with this message:", font=(FONT, 10),
                 bg=BG, fg=MUTED).pack(side="left", padx=(0, 10))
        self.button(teach, "Save as spam", lambda: self.add("spam"),
                    "#fee2e2", RED).pack(side="left")
        self.button(teach, "Save as not spam", lambda: self.add("ham"),
                    "#dcfce7", "#166534").pack(side="left", padx=10)

        card = tk.Frame(body, bg=CARD, padx=18, pady=14,
                        highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="x")
        self.verdict = tk.Label(card, font=(FONT, 16, "bold"), bg=CARD)
        self.verdict.pack(anchor="w")
        self.detail = tk.Label(card, font=(FONT, 10), bg=CARD, fg=MUTED)
        self.detail.pack(anchor="w", pady=(2, 10))
        self.bar = tk.Canvas(card, height=10, bg="#e2e8f0", highlightthickness=0)
        self.bar.pack(fill="x")
        self.bar.bind("<Configure>", lambda e: self.draw_bar())

        self.status = tk.Label(body, font=(FONT, 9), bg=BG, fg=MUTED)
        self.status.pack(anchor="w", pady=(10, 0))
        self.show_status()
        self.clear()

    def button(self, parent, text, command, bg, fg):
        return tk.Button(parent, text=text, command=command, font=(FONT, 10, "bold"),
                         bg=bg, fg=fg, activebackground=bg, activeforeground=fg,
                         relief="flat", bd=0, padx=18, pady=8, cursor="hand2")

    def train(self):
        data = {clean(t): "spam" for t in SPAM}
        data.update({clean(t): "ham" for t in HAM})
        data.update(self.saved)
        model = make_pipeline(
            TfidfVectorizer(preprocessor=prepare, ngram_range=(1, 2)),
            MultinomialNB(alpha=0.5))
        self.model = model.fit(list(data), list(data.values()))

    def save(self, new_data):
        merged = {**self.saved, **new_data}
        try:
            with open(DATA_FILE, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["label", "text"])
                writer.writerows((label, text) for text, label in merged.items())
        except OSError as error:
            messagebox.showerror("Could not save", f"Close the CSV if it is open.\n\n{error}")
            return False
        self.saved = merged
        self.train()
        self.show_status()
        return True

    def add(self, label):
        message = clean(" ".join(self.entry.get("1.0", "end").split()))
        if not message:
            messagebox.showinfo("Spam Detector", "Please type a message first.")
            return
        shown = "spam" if label == "spam" else "not spam"
        if messagebox.askyesno(
                "Save example",
                f"Save as {shown}?\n\n{message}\n\n"
                "Check that no names or other personal details remain."):
            if self.save({message: label}):
                self.clear()

    def show_status(self):
        self.status.config(
            text=f"Trained on {len(SPAM + HAM)} sample messages "
                 f"and {len(self.saved):,} saved messages.")

    def draw_bar(self):
        self.bar.delete("all")
        width = self.bar.winfo_width() * self.score
        self.bar.create_rectangle(0, 0, width, 10, width=0,
                                  fill=RED if self.score >= 0.5 else GREEN)

    def check(self, event=None):
        message = self.entry.get("1.0", "end").strip()
        if not message:
            messagebox.showinfo("Spam Detector", "Please type a message first.")
            return "break"
        column = list(self.model.classes_).index("spam")
        self.score = self.model.predict_proba([message])[0][column]
        spam = self.score >= 0.5
        self.verdict.config(text="Likely spam" if spam else "Looks safe",
                            fg=RED if spam else GREEN)
        self.detail.config(text=f"Spam score: {self.score:.0%}")
        self.draw_bar()
        return "break"

    def clear(self):
        self.entry.delete("1.0", "end")
        self.score = 0
        self.verdict.config(text="Waiting for a message", fg=TEXT)
        self.detail.config(text="Press Ctrl+Enter or click Check message")
        self.draw_bar()

    def load(self):
        path = filedialog.askopenfilename(
            title="Choose a dataset",
            filetypes=[("All files", "*.*"), ("CSV files", "*.csv")])
        if not path:
            return
        try:
            data = read_dataset(path)
        except Exception as error:
            messagebox.showerror("Could not import dataset", str(error))
            return
        if self.save(data):
            self.clear()
            messagebox.showinfo("Spam Detector", f"Imported {len(data):,} messages.")


if __name__ == "__main__":
    try:  # sharper text on Windows
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    window = tk.Tk()
    SpamDetectorApp(window)
    window.mainloop()
