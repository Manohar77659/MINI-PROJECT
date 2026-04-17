import re
import joblib
from flask import Flask, render_template, request, redirect, session
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

# ===============================
# LOAD MODEL
# ===============================
model = joblib.load("saved_model/severity_model.pkl")

# ===============================
# FLASK SETUP
# ===============================
app = Flask(__name__)
app.secret_key = "fmc_secret_key"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///fmc.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ===============================
# DATABASE MODEL
# ===============================
class Complaint(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    text = db.Column(db.Text, nullable=False)
    severity = db.Column(db.String(20), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# ===============================
# TEXT CLEANING
# ===============================
def clean_text(text_input):
    text_input = str(text_input).lower()
    text_input = re.sub(r"http\S+|www\S+", "", text_input)
    text_input = re.sub(r"[^a-zA-Z\s]", " ", text_input)
    text_input = re.sub(r"\s+", " ", text_input)
    return text_input.strip()

# ===============================
# SAFETY OVERRIDE LOGIC
# ===============================
HIGH_PRIORITY_KEYWORDS = [
    "fire", "explosion", "weapon", "gun", "knife", "violence",
    "fight", "murder", "rape", "harassment", "blood", "attack",
    "accident", "electric shock", "gas leak", "chemical leak",
    "emergency", "short circuit", "smoke"
]

def predict_severity(text_input):
    cleaned = clean_text(text_input)

    # 🔥 Safety override
    if any(re.search(rf"\b{kw}\b", cleaned) for kw in HIGH_PRIORITY_KEYWORDS):
        return "High", 100.0

    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence = round(float(max(probabilities)) * 100, 2)

    return prediction, confidence

# ===============================
# ROUTES
# ===============================

# 1️⃣ Institution Page
@app.route("/")
def index():
    return render_template("index.html")


# 2️⃣ Login Page
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    # 🔥 Store selected college in session
    if request.method == "GET":
        college = request.args.get("college")
        if college:
            session["college"] = college

    college = session.get("college", "default")

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        # 🔐 Hardcoded login
        if email == "0241csaitwi007@niet.co.in" and password == "12345":
            session["user"] = email
            return redirect("/complaint")
        else:
            error = "Invalid credentials"

    return render_template("login.html", error=error, college=college)


# 3️⃣ Complaint Page (Protected)
@app.route("/complaint", methods=["GET", "POST"])
def complaint():

    if "user" not in session:
        return redirect("/login")

    prediction = None
    confidence = None
    complaint_text = ""

    if request.method == "POST":
        complaint_text = request.form.get("complaint", "").strip()

        if complaint_text:
            prediction, confidence = predict_severity(complaint_text)

            new_complaint = Complaint(
                text=complaint_text,
                severity=prediction,
                confidence=confidence
            )
            db.session.add(new_complaint)
            db.session.commit()

    return render_template(
        "complaint.html",
        prediction=prediction,
        confidence=confidence,
        complaint_text=complaint_text
    )


# 4️⃣ Admin Dashboard
@app.route("/admin")
def admin():
    complaints = Complaint.query.order_by(Complaint.timestamp.desc()).all()
    return render_template("admin.html", complaints=complaints)


# 5️⃣ Logout
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


# ===============================
# RUN APP
# ===============================
if __name__ == "__main__":
    app.run(debug=True)