import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/cleaned_student_data.csv")
# print(df.head())
# print(df.shape)
categorical_columns = df.select_dtypes(include="str").columns
# print(categorical_columns)
# for column in categorical_columns:
    # print(column, ":", df[column].unique())
X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

# print(X.shape)
# print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42
)
# print(X_train.shape)
# print(X_test.shape)
# print(y_train.shape)
# print(y_test.shape)

#preprocessing text into numbers
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ],
    remainder="passthrough"
)
#pipeline linear regression model
linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

linear_model.fit(X_train, y_train)

y_pred = linear_model.predict(X_test)

# print(y_pred[:10])
# print(y_test.head(10))

mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
print("RMSE:", rmse)
r2 = r2_score(y_test, y_pred)
print("R² Score:", r2)


# Random Forest Model
random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ]
)

random_forest_model.fit(X_train, y_train)

rf_pred = random_forest_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = mean_squared_error(y_test, rf_pred) ** 0.5
rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Results")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R² Score:", rf_r2)

# Gradient Boosting Model
gradient_boosting_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        ))
    ]
)

gradient_boosting_model.fit(X_train, y_train)

gb_pred = gradient_boosting_model.predict(X_test)

gb_mae = mean_absolute_error(y_test, gb_pred)
gb_rmse = mean_squared_error(y_test, gb_pred) ** 0.5
gb_r2 = r2_score(y_test, gb_pred)

print("\nGradient Boosting Results")
print("MAE:", gb_mae)
print("RMSE:", gb_rmse)
print("R² Score:", gb_r2)


#error clc
# errors = y_test - y_pred
# error_analysis = pd.DataFrame({
#     "Actual": y_test,
#     "Predicted": y_pred,
#     "Error": errors,
#     "Absolute_Error": abs(errors)
# })

# print("\nLargest Prediction Errors:")
# print(error_analysis.sort_values("Absolute_Error", ascending=False).head(10))
# largest_error_indices = error_analysis.sort_values(
#     "Absolute_Error",
#     ascending=False
# ).head(10).index

# print("\nFeatures of Largest Error Cases:")
# print(df.loc[largest_error_indices].to_string())


# XGBoost Model
xgboost_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(
            n_estimators=100,
            random_state=42
        ))
    ]
)

xgboost_model.fit(X_train, y_train)

xgb_pred = xgboost_model.predict(X_test)

xgb_mae = mean_absolute_error(y_test, xgb_pred)
xgb_rmse = mean_squared_error(y_test, xgb_pred) ** 0.5
xgb_r2 = r2_score(y_test, xgb_pred)

print("\nXGBoost Results")
print("MAE:", xgb_mae)
print("RMSE:", xgb_rmse)
print("R² Score:", xgb_r2)


# Ridge Regression Model
ridge_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=10))
    ]
)

ridge_model.fit(X_train, y_train)

ridge_pred = ridge_model.predict(X_test)

ridge_mae = mean_absolute_error(y_test, ridge_pred)
ridge_rmse = mean_squared_error(y_test, ridge_pred) ** 0.5
ridge_r2 = r2_score(y_test, ridge_pred)

print("\nRidge Regression Results")
print("MAE:", ridge_mae)
print("RMSE:", ridge_rmse)
print("R² Score:", ridge_r2)

# 5-Fold Cross-Validation for Ridge Regression
ridge_cv_scores = cross_val_score(
    ridge_model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("\nRidge Regression Cross-Validation")
print("R² Scores:", ridge_cv_scores)
print("Average R²:", ridge_cv_scores.mean())
print("Standard Deviation:", ridge_cv_scores.std())



# ==============================
# MODEL COMPARISON TABLE
# ==============================

model_results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Ridge Regression",
        "Random Forest",
        "Gradient Boosting",
        "XGBoost"
    ],
    "MAE": [
        mae,
        ridge_mae,
        rf_mae,
        gb_mae,
        xgb_mae
    ],
    "RMSE": [
        rmse,
        ridge_rmse,
        rf_rmse,
        gb_rmse,
        xgb_rmse
    ],
    "R2_Score": [
        r2,
        ridge_r2,
        rf_r2,
        gb_r2,
        xgb_r2
    ]
})

# Sort best model first
model_results = model_results.sort_values(
    by="R2_Score",
    ascending=False
).reset_index(drop=True)

print("\n========== MODEL COMPARISON ==========")
print(model_results.round(4))

# Save model comparison table
model_results.to_csv(
    "data/processed/model_comparison.csv",
    index=False
)

# R2 SCORE COMPARISON GRAPH

plt.figure(figsize=(10, 6))

bars = plt.bar(
    model_results["Model"],
    model_results["R2_Score"]
)

plt.title("Model Comparison Based on R² Score")
plt.xlabel("Machine Learning Models")
plt.ylabel("R² Score")

plt.ylim(0, 1)

plt.xticks(rotation=20)

# Display score above each bar
for bar in bars:
    score = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.01,
        f"{score:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.show()


import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump(ridge_model, "models/ridge_model.pkl")

print("\nBest model saved successfully!")