import joblib
import pandas as pd

model = joblib.load("models/ridge_model.pkl")
preprocessor = model.named_steps["preprocessor"]
ridge = model.named_steps["model"]

print("Intercept:", ridge.intercept_)
feature_names = preprocessor.get_feature_names_out()
for name, coef in zip(feature_names, ridge.coef_):
    print(f"{name}: {coef:.6f}")
