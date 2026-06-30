import os
import joblib


def try_load_model(model_path: str):
    """Load a model from disk.

    Returns:
      (model_or_none, error_message_or_none)
    """
    if not model_path:
        return None, "Model path not provided"

    if not os.path.exists(model_path):
        return None, f"Model file not found: {model_path}"

    try:
        model = joblib.load(model_path)
        return model, None
    except Exception as e:
        return None, f"Failed to load model: {e}"


def format_indian_rupees(value):
    try:
        v = float(value)
    except Exception:
        return str(value)

    # Convert to int for formatting.
    v = int(round(v))

    s = str(v)
    # last 3 digits
    last3 = s[-3:]
    other = s[:-3]
    if other:
        # groups of 2 digits
        parts = []
        while len(other) > 2:
            parts.append(other[-2:])
            other = other[:-2]
        if other:
            parts.append(other)
        parts.reverse()
        return f"₹{','.join(parts)}.{last3}"

    return f"₹{last3}"

