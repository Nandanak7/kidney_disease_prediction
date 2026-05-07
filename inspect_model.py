import joblib

try:
    model = joblib.load('best_model.joblib')
    print("Model type:", type(model))
    
    # Try common attributes
    attrs = ['feature_name_', 'feature_names_in_', 'feature_name_in_', 'feature_names']
    for attr in attrs:
        if hasattr(model, attr):
            print(f"{attr}: {getattr(model, attr)}")
            
    # Try Booster if it exists
    if hasattr(model, 'booster_'):
        try:
            print("Booster feature names:", model.booster_.feature_name())
        except Exception as e:
            print("Booster name error:", e)
            
    # Try digging into the model structure for LGBM
    try:
        import lightgbm as lgb
        if isinstance(model, lgb.LGBMClassifier):
            # Try to see if it's stored in the classes or something
            pass
    except:
        pass

except Exception as e:
    print("Inspection error:", e)

try:
    encoder = joblib.load('label_encoder.joblib')
    print("Encoder loaded successfully:", type(encoder))
    if hasattr(encoder, 'classes_'):
        print("Classes:", list(encoder.classes_))
except Exception as e:
    print("Error loading encoder:", e)
