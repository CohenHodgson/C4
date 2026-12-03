from pathlib import Path

from flask import Flask, jsonify, render_template, request
import backend

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/api/status")
def status():
    return jsonify({
        "device": backend.device,
        "model_name": backend.loaded_model_name,
        "model_loaded": backend.loaded_model_name is not None,
    })

@app.post("/api/model")
def upload_model():
    file = request.files.get("model")
    if file is None or not file.filename:
        return jsonify({"error": "Choose a .pth or .pt model file."}), 400
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pth", ".pt"}:
        return jsonify({"error": "Only .pth and .pt model files are supported."}), 400
    # Use a fixed server-side filename rather than trusting the uploaded path.
    destination = MODEL_DIR / "uploaded_model.pth"
    file.save(destination)
    try:
        model_name = backend.load_web_model(destination, Path(file.filename).name)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        return jsonify({"error": f"Could not load this model: {exc}"}), 400
    return jsonify({"model_name": model_name, "device": backend.device})

@app.post("/api/new-game")
def new_game():
    data = request.get_json(silent=True) or {}
    try:
        game = backend.new_web_game(
            mode=data.get("mode", "pvp"),
            human_player=data.get("human_player", 1),
            first=data.get("first", 1),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(game)

@app.post("/api/move")
def move():
    data = request.get_json(silent=True) or {}
    try:
        game = backend.web_move(data.get("game_id", ""), data.get("column"))
    except KeyError as exc:
        return jsonify({"error": str(exc).strip("'")}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(game)

if __name__ == "__main__":
    print(f"Connect 4 web interface running; backend device: {backend.device}")
    app.run(host="127.0.0.1", port=5000, debug=False)
