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