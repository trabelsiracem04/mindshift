from flask import Blueprint, jsonify, request, render_template
from app.inference import predict_anxiety, predict_profile, ModelNotReadyError

main = Blueprint("main", __name__)

@main.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@main.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "service": "GameCalm AI backend"})


@main.route("/predict", methods=["POST"])
def predict():
    try:
        user_input = request.get_json(force=True)
        result = predict_anxiety(user_input)
        return jsonify(result), 200
    except ModelNotReadyError as e:
        return jsonify({"error": str(e)}), 503
    except KeyError as e:
        return jsonify({"error": f"Missing required field: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


@main.route("/profile", methods=["POST"])
def profile():
    try:
        user_input = request.get_json(force=True)
        result = predict_profile(user_input)
        return jsonify(result), 200
    except ModelNotReadyError as e:
        return jsonify({"error": str(e)}), 503
    except KeyError as e:
        return jsonify({"error": f"Missing required field: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500
