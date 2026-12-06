from flask import Flask, render_template, request, redirect, url_for, session, send_file
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

import tensorflow as tf
import numpy as np
from PIL import Image
import os
from datetime import datetime


app = Flask(__name__)

# ==================================================
# APP SETTINGS
# ==================================================

app.secret_key = "glauco-ai-secret-key"


# ==================================================
# DATABASE
# ==================================================

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///glauco_ai.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# ==================================================
# PATIENT TABLE
# ==================================================

class Patient(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(120),
        unique=True,
        nullable=False
    )

    phone = db.Column(
        db.String(20)
    )

    age = db.Column(
        db.Integer
    )

    gender = db.Column(
        db.String(20)
    )

    password = db.Column(
        db.String(200),
        nullable=False
    )


# ==================================================
# PREDICTION TABLE
# ==================================================

class Prediction(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patient.id"),
        nullable=False
    )

    image = db.Column(
        db.String(300)
    )

    result = db.Column(
        db.String(100)
    )

    confidence = db.Column(
        db.Float
    )

    date = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )


# Create database
with app.app_context():
    db.create_all()


# ==================================================
# LOAD MODEL
# ==================================================

MODEL_PATH = "baseline_cnn_glaucoma.keras"

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ==================================================
# FOLDERS
# ==================================================

UPLOAD_FOLDER = "static/uploads"

REPORT_FOLDER = "reports"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

os.makedirs(
    REPORT_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ==================================================
# GLAUCOMA PREDICTION
# ==================================================

def predict_glaucoma(image_path):

    # Open image
    image = Image.open(
        image_path
    ).convert("RGB")

    # Resize
    image = image.resize(
        (224, 224)
    )

    # Convert to array
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Normalize
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Model prediction
    prediction = float(
        model.predict(
            image_array,
            verbose=0
        )[0][0]
    )

    # Classification
    if prediction >= 0.5:

        result = "GLAUCOMA DETECTED"

        confidence = prediction * 100

    else:

        result = "GLAUCOMA NOT DETECTED"

        confidence = (1 - prediction) * 100

    return result, confidence


# ==================================================
# REGISTER
# ==================================================

@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    if request.method == "POST":

        name = request.form["name"]

        email = request.form["email"]

        phone = request.form["phone"]

        age = request.form["age"]

        gender = request.form["gender"]

        password = request.form["password"]

        # Check existing email
        existing_patient = Patient.query.filter_by(
            email=email
        ).first()

        if existing_patient:

            return render_template(
                "register.html",
                error="Email already registered."
            )

        # Hash password
        hashed_password = generate_password_hash(
            password
        )

        patient = Patient(

            name=name,

            email=email,

            phone=phone,

            age=age,

            gender=gender,

            password=hashed_password
        )

        db.session.add(
            patient
        )

        db.session.commit()

        return redirect(
            url_for("login")
        )

    return render_template(
        "register.html"
    )


# ==================================================
# LOGIN
# ==================================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if request.method == "POST":

        email = request.form["email"]

        password = request.form["password"]

        patient = Patient.query.filter_by(
            email=email
        ).first()

        if patient and check_password_hash(
            patient.password,
            password
        ):

            session["patient_id"] = patient.id

            session["patient_name"] = patient.name

            return redirect(
                url_for("dashboard")
            )

        return render_template(
            "login.html",
            error="Invalid email or password."
        )

    return render_template(
        "login.html"
    )


# ==================================================
# LOGOUT
# ==================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# ==================================================
# DASHBOARD
# ==================================================

@app.route("/dashboard")
def dashboard():

    if "patient_id" not in session:

        return redirect(
            url_for("login")
        )

    patient = Patient.query.get(
        session["patient_id"]
    )

    predictions = Prediction.query.filter_by(
        patient_id=patient.id
    ).order_by(
        Prediction.date.desc()
    ).all()

    return render_template(
        "dashboard.html",
        patient=patient,
        predictions=predictions
    )


# ==================================================
# SCREENING / PREDICTION
# ==================================================

@app.route(
    "/screening",
    methods=["GET", "POST"]
)
def screening():

    if "patient_id" not in session:

        return redirect(
            url_for("login")
        )

    result = None

    confidence = None

    image_path = None

    prediction_id = None

    if request.method == "POST":

        # Check image field
        if "image" not in request.files:

            return render_template(
                "screening.html",
                error="Please select an image."
            )

        file = request.files["image"]

        # Check empty file
        if file.filename == "":

            return render_template(
                "screening.html",
                error="Please select an image."
            )

        # Save uploaded image
        filename = file.filename

        save_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(
            save_path
        )

        # Run prediction
        result, confidence = predict_glaucoma(
            save_path
        )

        image_path = "/" + save_path.replace(
            "\\",
            "/"
        )

        # Save prediction
        prediction_record = Prediction(

            patient_id=session["patient_id"],

            image=image_path,

            result=result,

            confidence=confidence
        )

        db.session.add(
            prediction_record
        )

        db.session.commit()

        # Get prediction ID
        prediction_id = prediction_record.id

    return render_template(
        "screening.html",

        result=result,

        confidence=confidence,

        image_path=image_path,

        prediction_id=prediction_id
    )


# ==================================================
# CREATE PDF REPORT
# ==================================================

def create_pdf_report(
    patient,
    prediction_record
):

    filename = (
        f"report_{prediction_record.id}.pdf"
    )

    report_path = os.path.join(
        REPORT_FOLDER,
        filename
    )

    c = canvas.Canvas(
        report_path,
        pagesize=A4
    )

    width, height = A4


    # ---------------- TITLE ----------------

    c.setFont(
        "Helvetica-Bold",
        20
    )

    c.drawCentredString(
        width / 2,
        height - 60,
        "GLAUCO-AI"
    )

    c.setFont(
        "Helvetica-Bold",
        16
    )

    c.drawCentredString(
        width / 2,
        height - 90,
        "Glaucoma Screening Report"
    )


    # ---------------- PATIENT DETAILS ----------------

    c.setFont(
        "Helvetica",
        12
    )

    y = height - 140

    c.drawString(
        60,
        y,
        f"Patient Name: {patient.name}"
    )

    y -= 25

    c.drawString(
        60,
        y,
        f"Age: {patient.age}"
    )

    y -= 25

    c.drawString(
        60,
        y,
        f"Gender: {patient.gender}"
    )

    y -= 25

    c.drawString(
        60,
        y,
        f"Email: {patient.email}"
    )

    y -= 25

    c.drawString(
        60,
        y,
        f"Date: {prediction_record.date.strftime('%d-%m-%Y %H:%M')}"
    )


    # ---------------- RESULT ----------------

    y -= 50

    c.setFont(
        "Helvetica-Bold",
        14
    )

    c.drawString(
        60,
        y,
        "AI Screening Result"
    )

    y -= 30

    c.setFont(
        "Helvetica",
        12
    )

    c.drawString(
        60,
        y,
        f"Result: {prediction_record.result}"
    )

    y -= 25

    c.drawString(
        60,
        y,
        f"Model Confidence: {prediction_record.confidence:.2f}%"
    )

    y -= 40

    c.drawString(
        60,
        y,
        "Model: MobileNetV2 CNN with Transfer Learning"
    )


    # ---------------- DISCLAIMER ----------------

    y -= 60

    c.setFont(
        "Helvetica-Bold",
        11
    )

    c.drawString(
        60,
        y,
        "Disclaimer:"
    )

    y -= 20

    c.setFont(
        "Helvetica",
        9
    )

    c.drawString(
        60,
        y,
        "This AI result is intended for academic and screening purposes only."
    )

    y -= 15

    c.drawString(
        60,
        y,
        "It should not replace professional eye examination or medical diagnosis."
    )


    # Save PDF
    c.save()

    return report_path


# ==================================================
# DOWNLOAD PDF REPORT
# ==================================================

@app.route(
    "/download_report/<int:prediction_id>"
)
def download_report(
    prediction_id
):

    # Check login
    if "patient_id" not in session:

        return redirect(
            url_for("login")
        )

    # Find patient's prediction
    prediction_record = Prediction.query.filter_by(

        id=prediction_id,

        patient_id=session["patient_id"]

    ).first()

    if not prediction_record:

        return "Report not found.", 404


    # Find patient
    patient = Patient.query.get(
        session["patient_id"]
    )


    # Create report
    report_path = create_pdf_report(
        patient,
        prediction_record
    )


    # Download
    return send_file(
        report_path,
        as_attachment=True
    )


# ==================================================
# HOME
# ==================================================

@app.route("/")
def home():

    if "patient_id" in session:

        return redirect(
            url_for("dashboard")
        )

    return redirect(
        url_for("login")
    )


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )