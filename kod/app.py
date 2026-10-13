import os

from flask import Flask, jsonify, render_template, request

from ml_logic import load_model, predict

app = Flask(__name__)

try:
    MODEL = load_model()
except FileNotFoundError:
    MODEL = None


def _extract_features(data) -> list:
    if isinstance(data, dict) and "features" in data:
        values = data["features"]
    else:
        values = [data.get(f"x{i}") for i in range(4)]
    if len(values) != 4 or any(v in (None, "") for v in values):
        raise ValueError("Podaj 4 wartosci, np. 5.1, 3.5, 1.4, 0.2")
    return [float(v) for v in values]


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    if request.method == "POST":
        try:
            features = _extract_features(request.form)
            if MODEL is None:
                error = "Brak modelu - najpierw uruchom train_model.py"
            else:
                result = predict(MODEL, features)
        except ValueError as e:
            error = str(e)
    return render_template("index.html", result=result, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if MODEL is None:
        return jsonify(error="Model nie jest wczytany (brak model.pkl)"), 503
    try:
        features = _extract_features(request.get_json(silent=True) or request.form)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(features=features, species=predict(MODEL, features))


@app.route("/health")
def health():
    return jsonify(status="ok", model_loaded=MODEL is not None)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
