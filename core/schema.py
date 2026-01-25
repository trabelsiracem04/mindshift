# core/schema.py

REQUIRED_FIELDS = ["Hours", "Platform", "Playstyle", "SPIN_T", "SWL_T"]

PLATFORM_VALUES = {"PC", "Console", "Mobile"}
PLAYSTYLE_VALUES = {"Solo", "Multiplayer", "Competitive", "Casual"}

DEFAULT_INPUT = {
    "Hours": 10,
    "Platform": "PC",
    "Playstyle": "Solo",
    "SPIN_T": 10,
    "SWL_T": 20,
}

def validate_user_input(payload: dict) -> dict:
    """
    Validate and normalize incoming user input.
    Returns a cleaned dict with required fields.
    Raises ValueError with a clear message if invalid.
    """
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object (dict).")

    cleaned = {}

    for f in REQUIRED_FIELDS:
        if f not in payload:
            raise ValueError(f"Missing required field: {f}")
        cleaned[f] = payload[f]

    # Normalize Hours
    try:
        cleaned["Hours"] = float(cleaned["Hours"])
    except Exception:
        raise ValueError("Hours must be a number.")

    # Normalize SPIN_T and SWL_T
    try:
        cleaned["SPIN_T"] = float(cleaned["SPIN_T"])
        cleaned["SWL_T"] = float(cleaned["SWL_T"])
    except Exception:
        raise ValueError("SPIN_T and SWL_T must be numbers.")

    # Normalize categories (simple title-case)
    cleaned["Platform"] = str(cleaned["Platform"]).strip()
    cleaned["Playstyle"] = str(cleaned["Playstyle"]).strip()

    # Soft validation (don’t block demo hard)
    if cleaned["Platform"] not in PLATFORM_VALUES:
        # keep it, encoder will ignore unknown; but we warn later if needed
        pass

    if cleaned["Playstyle"] not in PLAYSTYLE_VALUES:
        pass

    return cleaned
