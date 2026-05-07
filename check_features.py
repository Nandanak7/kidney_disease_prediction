import joblib
import os

MODEL_PATH = "best_model.joblib"
try:
    model = joblib.load(MODEL_PATH)
    print("LOAD_SUCCESS")
    if hasattr(model, "n_features_"):
        print(f"N_FEATURES: {model.n_features_}")
    if hasattr(model, "feature_name_"):
        print(f"FEATURE_NAMES: {model.feature_name_}")
except Exception as e:
    print(f"LOAD_ERROR: {e}")
