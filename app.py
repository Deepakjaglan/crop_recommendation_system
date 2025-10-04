from flask import Flask, render_template, request, redirect, url_for, session, flash
import pickle
import numpy as np
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash  # For secure passwords
logged_in_user = None

app = Flask(__name__)
app.secret_key = "my_secret_key"  # Needed for sessions

# Load ML model
model = pickle.load(open("crop_model.pkl", "rb"))

# ---------------- Database Setup ----------------
def init_db():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------------- Home ----------------
@app.route("/")
def home():
    return render_template("home.html")

# ---------------- Register ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        hashed_password = generate_password_hash(password)  # Hash password for security

        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_password))
            conn.commit()
            flash("✅ Account created successfully! Please login.")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("⚠️ Username already exists, try another.")
            return redirect(url_for("register"))
        finally:
            conn.close()

    return render_template("register.html")

# ---------------- Login ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    global logged_in_user  # Use the global variable

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        # Check if someone is already logged in
        if logged_in_user is not None:
            # flash(f"⚠️ User '{logged_in_user}' is already logged in. Please logout first.")
            return redirect(url_for("login"))

        # Check credentials in database
        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()
        cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        conn.close()

        if row and check_password_hash(row[0], password):
            session["user"] = username
            logged_in_user = username  # Mark user as logged in
            flash("✅ Logged in successfully!")
            return redirect(url_for("predict"))
        else:
            flash("❌ Invalid credentials!")
            return redirect(url_for("login"))

    # Pass the currently logged-in user to the template
    return render_template("login.html", logged_in_user=logged_in_user)


# ---------------- Logout ----------------
@app.route("/logout")
def logout():
    global logged_in_user  # Use the global variable

    if "user" in session:
        logged_in_user = None  # Reset logged_in_user when someone logs out
        session.pop("user", None)
        flash("🚪 You have logged out.")
    return redirect(url_for("home"))


# ---------------- Crop Prediction ----------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        flash("⚠️ Please login first.")
        return redirect(url_for("login"))

    prediction = None
    errors = {}

    if request.method == "POST":
        try:
            N = float(request.form["N"])
            P = float(request.form["P"])
            K = float(request.form["K"])
            temperature = float(request.form["temperature"])
            humidity = float(request.form["humidity"])
            ph = float(request.form["ph"])
            rainfall = float(request.form["rainfall"])


            # Check if all inputs are zero
            if N == 0 and P == 0 and K == 0 and temperature == 0 and humidity == 0 and ph == 0 and rainfall == 0:
                errors["all_zero"] = "⚠️ All input values are zero. Crop cannot grow."
                return render_template("predict.html", errors=errors)

            # Validation
            if not (0 <= N <= 200):
                errors["N"] = "Nitrogen must be between 0–200"
            if not (0 <= P <= 200):
                errors["P"] = "Phosphorus must be between 0–200"
            if not (0 <= K <= 200):
                errors["K"] = "Potassium must be between 0–200"
            if not (0 <= temperature <= 50):
                errors["temperature"] = "Temperature must be 0–50 °C"
            if not (0 <= humidity <= 100):
                errors["humidity"] = "Humidity must be 0–100 %"
            if not (0 <= ph <= 14):
                errors["ph"] = "pH must be 0–14"
            if not (0 <= rainfall <= 300):
                errors["rainfall"] = "Rainfall must be 0–300 mm"

            if errors:  # If any field has error, don’t predict
                return render_template("predict.html", errors=errors)

            # Predict
            input_features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
            prediction = model.predict(input_features)[0]

        except Exception as e:
            flash(f"⚠️ Error: {e}")

    return render_template("predict.html", prediction=prediction, errors=errors)


if __name__ == "__main__":
    app.run(debug=True)
