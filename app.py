import os
import uuid
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image


app = Flask(__name__)

# ==============================
# CONFIGURATION
# ==============================

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5MB limit

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ==============================
# LOAD MODEL
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "mobilenetv2_best.keras")
model = load_model(model_path)

class_names = [
    "Apple_Apple_scab",
    "Apple_Black_rot",
    "Apple_Cedar_apple_rust",
    "Apple_healthy",
    "Blueberry_healthy",
    "Cherry_Powdery_mildew",
    "Cherry_healthy",
    "Corn_Cercospora_leaf_spot",
    "Corn_Common_rust",
    "Corn_Northern_Leaf_Blight",
    "Corn_healthy",
    "Grape_Black_rot",
    "Grape_Esca",
    "Grape_Leaf_blight",
    "Grape_healthy",
    "Orange_Haunglongbing",
    "Peach_Bacterial_spot",
    "Peach_healthy",
    "Pepper_Bacterial_spot",
    "Pepper_healthy",
    "Potato_Early_blight",
    "Potato_Late_blight",
    "Potato_healthy",
    "Raspberry_healthy",
    "Soybean_healthy",
    "Squash_Powdery_mildew",
    "Strawberry_Leaf_scorch",
    "Strawberry_healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites",
    "Tomato_Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_Mosaic_virus",
    "Tomato_healthy"
]

disease_info = {
    "Apple_scab": {
        "description": "Fungal disease causing dark scabby lesions on leaves.",
        "treatment": "Use fungicides and remove infected leaves."
    },
    "Apple_black_rot": {
        "description": "Causes dark rotting spots on leaves and fruits.",
        "treatment": "Prune infected areas and apply fungicide."
    },
    "Apple_healthy": {
        "description": "The plant is healthy.",
        "treatment": "No treatment required."
    },
    "Corn_common_rust": {
        "description": "Rust-colored pustules on leaves.",
        "treatment": "Use resistant varieties and fungicide if severe."
    },
    "Tomato_healthy": {
        "description": "The plant is healthy.",
        "treatment": "No treatment required."
    }
}

# ==============================
# HELPER FUNCTION
# ==============================

def allowed_file(filename):
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ==============================
# ROUTES
# ==============================

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/upload")
def upload():
    return render_template("upload.html")

@app.route("/predict", methods=["POST"])
def predict():

    filepath = None
    unique_filename = None

    # =========================
    # HANDLE FILE UPLOAD
    # =========================
    if "file" in request.files and request.files["file"].filename != "":
        file = request.files["file"]

        if file and allowed_file(file.filename):
            unique_filename = str(uuid.uuid4()) + "_" + secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
            file.save(filepath)

    # =========================
    # HANDLE CAMERA IMAGE
    # =========================
    elif "camera_image" in request.form and request.form["camera_image"] != "":
        image_data = request.form["camera_image"]

        # Remove base64 header
        header, encoded = image_data.split(",", 1)
        image_bytes = base64.b64decode(encoded)

        image_file = Image.open(BytesIO(image_bytes))

        unique_filename = str(uuid.uuid4()) + "_camera.png"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        image_file.save(filepath)

    else:
        return redirect(url_for("upload"))

    # =========================
    # PROCESS IMAGE
    # =========================
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = round(float(np.max(prediction)) * 100, 2)

    # =========================
    # FORMAT PREDICTION LABEL
    # =========================
    # Make display-friendly name
    display_prediction = predicted_class.replace("_", " ")

    # Normalize key for disease_info lookup
    info_key = predicted_class.lower()

    info = disease_info.get(info_key, {})
    description = info.get("description", "Detailed description currently unavailable.")
    treatment = info.get("treatment", "Consult agricultural expert for further guidance.")

    return render_template(
        "result.html",
        prediction=display_prediction,
        confidence=confidence,
        image_file=unique_filename,
        description=description,
        treatment=treatment
    )

# ==============================

if __name__ == "__main__":
    app.run(debug=True)