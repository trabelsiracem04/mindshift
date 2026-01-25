from flask import Blueprint, jsonify, request, render_template
from app.inference import predict_anxiety, predict_profile, ModelNotReadyError
from app.recommendations import get_comprehensive_recommendations, format_recommendations_for_display
from app.dashboard import get_dataset_statistics, get_cluster_statistics, get_model_performance

main = Blueprint("main", __name__)

@main.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@main.route("/dashboard", methods=["GET"])
def dashboard():
    """Display dashboard with dataset statistics and visualizations."""
    stats = get_dataset_statistics()
    clusters = get_cluster_statistics()
    model_perf = get_model_performance()
    
    return render_template("dashboard.html", 
                         stats=stats, 
                         clusters=clusters, 
                         model_perf=model_perf)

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


@main.route("/recommendations", methods=["POST"])
def recommendations():
    """
    Get personalized recommendations based on anxiety level and profile.
    Expects JSON with: cluster_id (int) and anxiety_band (str: LOW/MID/HIGH)
    """
    try:
        user_input = request.get_json(force=True)
        
        # Extract cluster_id and anxiety_band
        cluster_id = user_input.get("cluster_id")
        anxiety_band = user_input.get("anxiety_band")
        
        if cluster_id is None or anxiety_band is None:
            return jsonify({"error": "Missing required fields: cluster_id and anxiety_band"}), 400
        
        # Generate recommendations
        recs = get_comprehensive_recommendations(cluster_id, anxiety_band)
        formatted_recs = format_recommendations_for_display(recs)
        
        return jsonify(formatted_recs), 200
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


@main.route("/complete-analysis", methods=["POST"])
def complete_analysis():
    """
    Get complete analysis: anxiety prediction, profile, and recommendations in one call.
    """
    try:
        user_input = request.get_json(force=True)
        
        # Get anxiety prediction
        anxiety_result = predict_anxiety(user_input)
        
        # Get profile prediction
        profile_result = predict_profile(user_input)
        
        # Get recommendations
        recs = get_comprehensive_recommendations(
            profile_result["cluster_id"], 
            anxiety_result["anxiety_band"]
        )
        formatted_recs = format_recommendations_for_display(recs)
        
        # Combine all results
        complete_result = {
            "anxiety_prediction": anxiety_result,
            "profile_prediction": profile_result,
            "recommendations": formatted_recs
        }
        
        return jsonify(complete_result), 200
    except ModelNotReadyError as e:
        return jsonify({"error": str(e)}), 503
    except KeyError as e:
        return jsonify({"error": f"Missing required field: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500

