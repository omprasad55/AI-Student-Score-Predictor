import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df= pd.read_csv("data/raw/StudentPerformanceFactors.csv")
# print(df.head())
# print(df.shape)
# print(df.columns)
# for column in df.columns:
#     print(column)
#print(df.dtypes)
#print(df.isnull().sum())
# print(df.duplicated().sum())
# print(df["Internet_Access"].unique())
# categorical_columns = df.select_dtypes(include="str").columns
# for column in categorical_columns:
#     print(column, ":", df[column].unique())
# print(df["Teacher_Quality"].mode())
missing_columns = [
    "Teacher_Quality",
    "Parental_Education_Level",
    "Distance_from_Home"
]

for column in missing_columns:
    df[column] = df[column].fillna(df[column].mode()[0])
# print(df.isnull().sum())
# print(df["Exam_Score"].describe())
# print(df[df["Exam_Score"] > 100])
df.loc[df["Exam_Score"] > 100, "Exam_Score"] = 100
# print(df["Exam_Score"].max())


#EDA
#histogram
# sns.histplot(df["Exam_Score"], kde=True)
# plt.title("Distribution of Exam Scores")
# plt.xlabel("Exam Score")
# plt.ylabel("Number of Students")
# # plt.show()
# #correlation
# numeric_df = df.select_dtypes(include="number")
# correlation_matrix = numeric_df.corr()
# #print(correlation_matrix["Exam_Score"].sort_values(ascending=False))

# plt.figure(figsize=(8, 6))
# #heatmap
# sns.heatmap(
#     correlation_matrix,
#     annot=True,
#     cmap="coolwarm",
#     fmt=".2f"
# )

# plt.title("Correlation Heatmap of Numerical Features")
# plt.tight_layout()
# plt.show()

#grouping by categories
# print(df.groupby("Motivation_Level")["Exam_Score"].mean())
# #barplot
# sns.barplot(
#     data=df,
#     x="Motivation_Level",
#     y="Exam_Score",
#     order=["Low", "Medium", "High"]
# )

# plt.title("Average Exam Score by Motivation Level")
# plt.xlabel("Motivation Level")
# plt.ylabel("Average Exam Score")
# plt.show()

# Save the cleaned dataset
df.to_csv("data/processed/cleaned_student_data.csv", index=False)