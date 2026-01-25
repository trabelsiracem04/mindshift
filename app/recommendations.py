# app/recommendations.py

def get_game_type_recommendation(cluster_id, anxiety_band):
    """
    Recommend game types based on cluster and anxiety level.
    
    Args:
        cluster_id: Cluster ID (0-2)
        anxiety_band: "LOW", "MID", or "HIGH"
    
    Returns:
        String recommendation
    """
    # Normalize anxiety band
    gad_level = anxiety_band.lower()
    if gad_level == "mid":
        gad_level = "medium"
    
    rules = {
        0: {  # Focused Players
            "low": "Competitive ranked games or deep single-player campaigns",
            "medium": "Structured gaming sessions with regular breaks every 60-90 minutes",
            "high": "Casual games with reduced playtime and stress management focus"
        },
        1: {  # College Gamers
            "low": "Social multiplayer games with friends and team-based activities",
            "medium": "Short gaming sessions after study with social interaction",
            "high": "Strict time limits with focus on stress management techniques"
        },
        2: {  # Young Students
            "low": "Educational games and age-appropriate multiplayer experiences",
            "medium": "Time-limited play with parental guidance",
            "high": "Reduce gaming frequency, focus on offline activities and hobbies"
        }
    }
    
    # Default if cluster not found
    if cluster_id not in rules:
        cluster_id = 1
    
    return rules[cluster_id].get(gad_level, rules[cluster_id]["medium"])


def get_comprehensive_recommendations(cluster_id, anxiety_band):
    """
    Generate comprehensive recommendations based on cluster and anxiety level.
    
    Args:
        cluster_id: Cluster ID (0-2)
        anxiety_band: "LOW", "MID", or "HIGH"
    
    Returns:
        Dictionary with comprehensive recommendations
    """
    # Normalize anxiety band
    gad_level = anxiety_band.lower()
    if gad_level == "mid":
        gad_level = "medium"
    
    recs = {}
    
    # 1. Optimal Weekly Gaming Hours
    optimal_hours_map = {
        "low": {0: 30, 1: 25, 2: 20},
        "medium": {0: 25, 1: 20, 2: 15},
        "high": {0: 20, 1: 15, 2: 10}
    }
    recs["optimal_hours"] = optimal_hours_map[gad_level].get(cluster_id, 20)
    
    # 2. Burnout Risk Assessment
    burnout_conditions = (
        (cluster_id == 0 and gad_level == "high") or
        (cluster_id == 1 and gad_level in ["medium", "high"]) or
        (cluster_id == 2 and gad_level == "high")
    )
    recs["burnout_risk"] = "High" if burnout_conditions else "Low"
    
    # 3. Playstyle Fit Analysis
    playstyle_map = {
        "low": "Well-Matched",
        "medium": "Moderately Strained",
        "high": "Misaligned - Consider Change"
    }
    recs["playstyle_fit"] = playstyle_map[gad_level]
    
    # 4. Toxicity Tolerance (0-100 scale)
    toxicity_map = {
        "low": {0: 70, 1: 60, 2: 50},
        "medium": {0: 50, 1: 40, 2: 30},
        "high": {0: 30, 1: 20, 2: 10}
    }
    recs["toxicity_tolerance"] = toxicity_map[gad_level].get(cluster_id, 40)
    
    # 5. Short Game Completion Probability
    completion_map = {
        "low": 0.8,
        "medium": 0.5,
        "high": 0.2
    }
    recs["short_game_completion_prob"] = completion_map[gad_level]
    
    # 6. Recommended Game Types
    recs["game_type"] = get_game_type_recommendation(cluster_id, anxiety_band)
    
    # 7. Break Schedule
    break_schedule_map = {
        "low": "Take a 10-minute break every 2 hours",
        "medium": "Take a 15-minute break every hour",
        "high": "Take a 20-minute break every 45 minutes"
    }
    recs["break_schedule"] = break_schedule_map[gad_level]
    
    # 8. Session Duration
    session_duration_map = {
        "low": {0: "2-3 hours", 1: "1.5-2.5 hours", 2: "1-2 hours"},
        "medium": {0: "1.5-2 hours", 1: "1-1.5 hours", 2: "45-90 minutes"},
        "high": {0: "45-60 minutes", 1: "30-45 minutes", 2: "30-45 minutes"}
    }
    recs["session_duration"] = session_duration_map[gad_level].get(cluster_id, "1 hour")
    
    # 9. Social Gaming Recommendation
    social_rec_map = {
        0: "Balance solo play with occasional multiplayer sessions to maintain social connections",
        1: "Continue social gaming with classmates, it's beneficial for your profile",
        2: "Mix gaming with real-world social activities appropriate for your age"
    }
    recs["social_recommendation"] = social_rec_map.get(cluster_id, "Find what works for you")
    
    # 10. Mental Health Tips
    mental_health_tips = {
        "low": [
            "Maintain your current healthy gaming habits",
            "Continue to balance gaming with other activities",
            "Set boundaries to preserve work-life balance"
        ],
        "medium": [
            "Monitor your gaming time and set daily limits",
            "Practice mindfulness before and after gaming sessions",
            "Ensure adequate sleep and physical activity",
            "Consider stress management techniques"
        ],
        "high": [
            "Significantly reduce gaming time",
            "Seek support from friends, family, or professionals",
            "Focus on anxiety-reduction activities (exercise, meditation)",
            "Set strict time limits and use app timers",
            "Consider consulting a mental health professional"
        ]
    }
    recs["mental_health_tips"] = mental_health_tips[gad_level]
    
    # 11. Recommended Activities (cluster-specific)
    activities_map = {
        "low": {
            0: ["Job search activities", "Skill-building courses", "Join gaming communities"],
            1: ["Study groups", "Campus activities", "Sports or exercise"],
            2: ["Educational hobbies", "Youth sports", "Creative projects"]
        },
        "medium": {
            0: ["Career development", "Networking events", "Outdoor activities"],
            1: ["Balance study and leisure", "Join clubs", "Practice time management"],
            2: ["Homework completion", "Family time", "Age-appropriate hobbies"]
        },
        "high": {
            0: ["Professional counseling", "Job applications", "Physical exercise"],
            1: ["Academic counseling", "Stress reduction workshops", "Meditation"],
            2: ["Talk to parents/counselors", "Outdoor play", "Reduce screen time"]
        }
    }
    recs["recommended_activities"] = activities_map[gad_level].get(cluster_id, activities_map[gad_level][1])
    
    return recs


def format_recommendations_for_display(recommendations):
    """
    Format recommendations into a user-friendly display format.
    
    Args:
        recommendations: Dictionary of recommendations
    
    Returns:
        Formatted string or dictionary for display
    """
    formatted = {
        "gaming_guidance": {
            "optimal_weekly_hours": f"{recommendations['optimal_hours']} hours per week",
            "session_duration": recommendations['session_duration'],
            "break_schedule": recommendations['break_schedule'],
            "game_type_suggestion": recommendations['game_type']
        },
        "wellness_indicators": {
            "burnout_risk": recommendations['burnout_risk'],
            "playstyle_alignment": recommendations['playstyle_fit'],
            "toxicity_tolerance_score": f"{recommendations['toxicity_tolerance']}/100",
            "task_completion_likelihood": f"{recommendations['short_game_completion_prob'] * 100:.0f}%"
        },
        "personalized_tips": {
            "social_gaming": recommendations['social_recommendation'],
            "mental_health_advice": recommendations['mental_health_tips'],
            "alternative_activities": recommendations['recommended_activities']
        }
    }
    
    return formatted
