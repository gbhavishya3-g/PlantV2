import os
import uuid
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models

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


label_map = {'Potato___Early_blight': 0,
 'Potato___Late_blight': 1,
 'Potato___healthy': 2,
 'Tomato___Bacterial_spot': 3,
 'Tomato___Early_blight': 4,
 'Tomato___Late_blight': 5,
 'Tomato___Leaf_Mold': 6,
 'Tomato___Septoria_leaf_spot': 7,
 'Tomato___Spider_mites Two-spotted_spider_mite': 8,
 'Tomato___Target_Spot': 9,
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 10,
 'Tomato___Tomato_mosaic_virus': 11,
 'Tomato___healthy': 12
}

plant_details = {

    # ================= POTATO =================

    "Potato___Early_blight": {
        "description": "Potato is one of the most important food crops globally and a staple source of carbohydrates. It grows best in cool climates and well-drained soil.",
        "problem": "Early blight is a fungal disease caused by Alternaria solani. It appears as brown concentric rings on older leaves, causing yellowing, drying, and significant yield reduction if untreated.",
        "solution": "Remove infected leaves immediately. Improve air circulation and avoid overhead irrigation. Rotate crops yearly and maintain proper plant spacing to reduce fungal spread.",
        "medicine": "Spray Mancozeb every 7–10 days.\n\nBuy Mancozeb: https://www.amazon.in/s?k=mancozeb+fungicide"
    },

    "Potato___Late_blight": {
        "description": "Potato is widely cultivated for food production and requires proper disease management to maintain productivity.",
        "problem": "Late blight is a severe fungal infection caused by Phytophthora infestans. It causes water-soaked dark patches on leaves and stems, leading to rapid plant collapse.",
        "solution": "Remove infected plants immediately. Improve drainage and avoid excessive watering. Monitor weather conditions as high humidity increases spread.",
        "medicine": "Use Copper fungicide or Metalaxyl-based systemic fungicide.\n\nBuy Copper Fungicide: https://www.amazon.in/s?k=copper+fungicide\nBuy Metalaxyl: https://www.amazon.in/s?k=metalaxyl+fungicide"
    },

    "Potato___healthy": {
        "description": "Potato is a nutritious root crop rich in carbohydrates, potassium, and vitamin C. Healthy potato plants have vibrant green leaves and strong stems.",
        "problem": "No disease detected. The plant appears healthy.",
        "solution": "Maintain proper irrigation schedule, adequate sunlight, and apply balanced fertilizers during growth stages.",
        "medicine": "Apply balanced NPK fertilizer periodically.\n\nBuy NPK Fertilizer: https://www.amazon.in/s?k=npk+fertilizer"
    },

    # ================= TOMATO =================

    "Tomato___Bacterial_spot": {
        "description": "Tomato is a nutrient-rich vegetable crop widely cultivated for culinary and commercial use.",
        "problem": "Bacterial spot causes small dark lesions on leaves and fruits. It reduces fruit quality and spreads rapidly in humid conditions.",
        "solution": "Remove infected leaves, avoid overhead watering, and ensure proper plant spacing.",
        "medicine": "Apply Copper-based bactericide spray.\n\nBuy Copper Spray: https://www.amazon.in/s?k=copper+fungicide"
    },

    "Tomato___Early_blight": {
        "description": "Tomato plants thrive in warm climates and require proper disease control for high yield.",
        "problem": "Early blight appears as brown concentric rings on leaves and stems, leading to premature leaf drop.",
        "solution": "Remove affected leaves, rotate crops annually, and maintain soil fertility.",
        "medicine": "Use Mancozeb spray regularly.\n\nBuy Mancozeb: https://www.amazon.in/s?k=mancozeb+fungicide"
    },

    "Tomato___Late_blight": {
        "description": "Tomato is a widely grown vegetable crop sensitive to fungal infections during humid weather.",
        "problem": "Late blight causes large dark lesions and white fungal growth underneath leaves.",
        "solution": "Improve air circulation and avoid waterlogging. Remove infected plants immediately.",
        "medicine": "Apply Copper fungicide or Metalaxyl.\n\nBuy Copper Fungicide: https://www.amazon.in/s?k=copper+fungicide"
    },

    "Tomato___Leaf_Mold": {
        "description": "Tomato plants require proper ventilation to prevent fungal growth in greenhouse or humid environments.",
        "problem": "Leaf mold causes yellow patches on upper leaf surfaces and olive-green mold underneath.",
        "solution": "Improve greenhouse ventilation and reduce humidity levels.",
        "medicine": "Use Chlorothalonil fungicide.\n\nBuy Chlorothalonil: https://www.amazon.in/s?k=chlorothalonil+fungicide"
    },

    "Tomato___Septoria_leaf_spot": {
        "description": "Tomato is highly productive when protected from leaf spot diseases.",
        "problem": "Septoria leaf spot causes small circular spots with dark borders and gray centers.",
        "solution": "Remove lower infected leaves and improve air circulation.",
        "medicine": "Spray Mancozeb every 7 days.\n\nBuy Mancozeb: https://www.amazon.in/s?k=mancozeb+fungicide"
    },

    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "description": "Tomato plants are vulnerable to pest infestations that reduce photosynthesis.",
        "problem": "Spider mites cause tiny yellow specks and webbing on leaves, leading to leaf drying.",
        "solution": "Spray water to reduce mites and introduce natural predators like ladybugs.",
        "medicine": "Apply Neem oil or Miticide.\n\nBuy Neem Oil: https://www.amazon.in/s?k=neem+oil+for+plants"
    },

    "Tomato___Target_Spot": {
        "description": "Tomato requires regular inspection to detect fungal infections early.",
        "problem": "Target spot forms circular lesions with concentric rings, reducing plant vigor.",
        "solution": "Remove infected leaves and apply preventive fungicide spray.",
        "medicine": "Use Copper fungicide spray.\n\nBuy Copper Spray: https://www.amazon.in/s?k=copper+fungicide"
    },

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "description": "Tomato is an economically important crop requiring pest management strategies.",
        "problem": "This viral infection causes yellowing, curling leaves, and stunted growth.",
        "solution": "Control whitefly population and remove infected plants immediately.",
        "medicine": "Use Imidacloprid-based insecticide.\n\nBuy Imidacloprid: https://www.amazon.in/s?k=imidacloprid+insecticide"
    },

    "Tomato___Tomato_mosaic_virus": {
        "description": "Tomato mosaic virus affects leaf coloration and plant growth.",
        "problem": "Leaves show mottled light and dark green patches and may become distorted.",
        "solution": "Remove infected plants and disinfect tools regularly.",
        "medicine": "No direct cure. Prevent spread and use resistant varieties."
    },

    "Tomato___healthy": {
        "description": "Tomato is rich in vitamins A and C and grows best in well-drained fertile soil.",
        "problem": "No disease detected. The plant appears healthy.",
        "solution": "Maintain regular watering and apply balanced fertilizers during flowering and fruiting stages.",
        "medicine": "Apply balanced NPK fertilizer.\n\nBuy NPK Fertilizer: https://www.amazon.in/s?k=npk+fertilizer"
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

    reverse_label_map = {int(v): k for k, v in label_map.items()}

# Load model
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(label_map))
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # Load image
    image = Image.open(filepath).convert("RGB")
    image = val_transform(image).unsqueeze(0)
    image = image.to(DEVICE)

    # Prediction
    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        class_id = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][class_id].item() * 100

    # Get class name from reverse map
    predicted_class = reverse_label_map[class_id]

    print("Predicted Class:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")

    # =========================
    # FORMAT PREDICTION LABEL
    # =========================
    # Make display-friendly name
    display_prediction = predicted_class.replace("_", " ")

    info = plant_details.get(predicted_class, {})
    description = info.get("description", "Detailed description currently unavailable.")
    problem = info.get("problem", "Problem details currently unavailable.")
    solution = info.get("solution", "Recommended solution currently unavailable.")
    medicine = info.get("medicine", "Suggested medicine currently unavailable.")

    return render_template(
        "result.html",
        prediction=display_prediction,
        confidence=confidence,
        image_file=unique_filename,
        description=description,
        problem=problem,
        solution=solution,
        medicine=medicine
    )

# ==============================``

if __name__ == "__main__":
    app.run(debug=True)