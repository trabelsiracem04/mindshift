def recommend_gametype(cluster_id, gad_level):

    rules = {
        0: {  # Focused Players
            "low": "Competitive ranked games",
            "medium": "Structured sessions with breaks",
            "high": "Casual games + reduced playtime"
        },
        1: {  # College Gamers
            "low": "Social multiplayer games",
            "medium": "Short sessions after study",
            "high": "Strict limits + stress management"
        },
        2: {  # Young Students
            "low": "Educational games",
            "medium": "Time-limited play",
            "high": "Reduce gaming, offline activities"
        }
    }

    return rules[cluster_id][gad_level]
def recommendations(cluster_id, gad):
    recs = {}

    # 1. Optimal Hours (Regression 10–35h)
    if gad == "low":
        recs["optimal_hours"] = {0: 30, 1: 25, 2: 20}[cluster_id]
    elif gad == "medium":
        recs["optimal_hours"] = {0: 25, 1: 20, 2: 15}[cluster_id]
    else:  # high
        recs["optimal_hours"] = {0: 20, 1: 15, 2: 10}[cluster_id]

    # 2. Burnout Risk (Binary)
    recs["burnout_risk"] = int(
        (cluster_id == 0 and gad == "high") or
        (cluster_id == 1 and gad in ["medium", "high"]) or
        (cluster_id == 2 and gad == "high")
    )

    # 3. Playstyle Fit (Multi-class)
    if gad == "low":
        recs["playstyle_fit"] = "matched"
    elif gad == "medium":
        recs["playstyle_fit"] = "strained"
    else:
        recs["playstyle_fit"] = "mismatched"

    # 4. Toxicity Tolerance (Regression 0–100)
    recs["toxicity_tolerance"] = {
        "low": {0: 70, 1: 60, 2: 50},
        "medium": {0: 50, 1: 40, 2: 30},
        "high": {0: 30, 1: 20, 2: 10}
    }[gad][cluster_id]

    # 5. Short Game Completion (Probability 0–1)
    recs["short_game_completion"] = {
        "low": 0.8,
        "medium": 0.5,
        "high": 0.2
    }[gad]

    return recs

