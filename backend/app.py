from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import torch
import librosa
import traceback
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATHS = {
    "ast_extractor": "models/ast_extractor_model",
}

MODEL_DISPLAY_NAMES = {
    "ast_extractor": "AST Feature Extractor Model",
    }

loaded_models = {}


def load_model(model_key):
    if model_key not in MODEL_PATHS:
        raise ValueError("Invalid model selected")

    if model_key not in loaded_models:
        model_path = MODEL_PATHS[model_key]

        feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
        model = AutoModelForAudioClassification.from_pretrained(model_path)

        model.to(device)
        model.eval()

        loaded_models[model_key] = {
            "feature_extractor": feature_extractor,
            "model": model
        }

    return loaded_models[model_key]


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Flask backend with multiple AST models is running",
        "available_models": list(MODEL_PATHS.keys())
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    selected_model = request.form.get("model", "ast_extractor")

    if selected_model not in MODEL_PATHS:
        return jsonify({"error": "Invalid model selected"}), 400

    audio_file = request.files["audio"]
    file_path = os.path.join(UPLOAD_FOLDER, audio_file.filename)
    audio_file.save(file_path)

    try:
        model_bundle = load_model(selected_model)
        feature_extractor = model_bundle["feature_extractor"]
        model = model_bundle["model"]

        audio, sr = librosa.load(file_path, sr=16000)

        inputs = feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        )

        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            confidence, predicted_class = torch.max(probs, dim=1)

        predicted_class = predicted_class.item()
        confidence = confidence.item() * 100

        labels = {
            0: "Real",
            1: "Fake"
        }

        prediction = labels.get(predicted_class, str(predicted_class))

        return jsonify({
            "model_used": MODEL_DISPLAY_NAMES[selected_model],
            "prediction": prediction,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
    	print("ERROR DURING PREDICTION:")
    	traceback.print_exc()
    	return jsonify({
        	"error": str(e)
    	}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)