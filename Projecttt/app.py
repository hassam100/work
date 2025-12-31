import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import os
import requests

# --- Dynamically get folder of app.py ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(BASE_DIR, "StudentPerformanceFactors.csv")

# --- GitHub raw CSV URL ---
GITHUB_URL = "https://raw.githubusercontent.com/username/repo/main/StudentPerformanceFactors.csv"
# <-- replace this with your actual GitHub raw CSV link

# --- Check if CSV exists, download if missing ---
if not os.path.exists(csv_file):
    st.warning("CSV file not found locally. Downloading from GitHub...")
    try:
        r = requests.get(GITHUB_URL)
        r.raise_for_status()  # raise error if request failed
        with open(csv_file, "wb") as f:
            f.write(r.content)
        st.success("CSV downloaded successfully!")
    except Exception as e:
        st.error(f"Failed to download CSV: {e}")

# --- Load CSV ---
try:
    df = pd.read_csv(csv_file)
    st.success("CSV loaded successfully!")
except Exception as e:
    st.error(f"Failed to load CSV: {e}")
    df = pd.DataFrame()  # empty DataFrame to avoid breaking the app

# --- Rest of your app code ---
st.dataframe(df)


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

# --------------------------------------------------
# Streamlit page config
# --------------------------------------------------
st.set_page_config(page_title="Student Failure Prediction", layout="wide")
st.title("📊 Student Performance & Failure Prediction")

# --------------------------------------------------
# Load Data
# --------------------------------------------------


st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Dataset Description")
st.dataframe(df.describe())

# --------------------------------------------------
# EDA Statistics
# --------------------------------------------------
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

eda_stats = pd.DataFrame({
    'Mean': df[numerical_cols].mean(),
    'Median': df[numerical_cols].median(),
    'Mode': df[numerical_cols].mode().iloc[0],
    'Std_Deviation': df[numerical_cols].std()
})

st.subheader("EDA Statistics")
st.dataframe(eda_stats)

# --------------------------------------------------
# Target Variable
# --------------------------------------------------
df['Fail'] = (df['Exam_Score'] < 50).astype(int)

# --------------------------------------------------
# Plots (EDA)
# --------------------------------------------------
st.subheader("Exploratory Data Analysis")

plt.figure(figsize=(7, 5))
sns.boxplot(x='Fail', y='Attendance', data=df)
plt.xticks([0, 1], ['Fail', 'Pass'])
plt.title('Attendance vs Failure')
st.pyplot(plt)
plt.clf()

# --------------------------------------------------
# Missing Values
# --------------------------------------------------
st.subheader("Missing Values")
st.write(df.isnull().sum())

df['Teacher_Quality'] = df['Teacher_Quality'].fillna(df['Teacher_Quality'].mode().iloc[0])
df['Parental_Education_Level'] = df['Parental_Education_Level'].fillna(
    df['Parental_Education_Level'].mode().iloc[0]
)
df['Distance_from_Home'] = df['Distance_from_Home'].fillna(
    df['Distance_from_Home'].mode().iloc[0]
)

plt.figure(figsize=(8, 5))
sns.histplot(df['Attendance'], bins=20, kde=True)
plt.title('Attendance Distribution')
plt.xlabel('Attendance (%)')
st.pyplot(plt)
plt.clf()

plt.figure(figsize=(8, 5))
sns.scatterplot(x='Attendance', y='Exam_Score', data=df)
plt.title('Attendance vs Exam Score')
st.pyplot(plt)
plt.clf()

plt.figure(figsize=(8, 5))
sns.boxplot(x='Motivation_Level', y='Attendance', data=df)
plt.title('Attendance by Motivation Level')
st.pyplot(plt)
plt.clf()

# --------------------------------------------------
# Features & Target
# --------------------------------------------------
X = df.drop(['Exam_Score', 'Fail'], axis=1)
y = df['Fail']

cat_cols = X.select_dtypes(include=['object']).columns
num_cols = X.select_dtypes(exclude=['object']).columns

numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocess = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ]
)

# --------------------------------------------------
# Updated Failure Threshold (same as your code)
# --------------------------------------------------
FAIL_THRESHOLD = df['Exam_Score'].quantile(0.25)
df['Fail'] = (df['Exam_Score'] < FAIL_THRESHOLD).astype(int)
y = df['Fail']

# --------------------------------------------------
# Train-Test Split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------------------------
# Model Pipeline
# --------------------------------------------------
clf = Pipeline(steps=[
    ('preprocess', preprocess),
    ('model', LogisticRegression(max_iter=1000, solver='lbfgs'))
])

st.subheader("Model Training")
clf.fit(X_train, y_train)
st.success("Model trained successfully!")

# --------------------------------------------------
# Evaluation
# --------------------------------------------------
y_pred = clf.predict(X_test)

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Failure Prediction')
plt.xlabel('Predicted')
plt.ylabel('Actual')
st.pyplot(plt)
plt.clf()

# --------------------------------------------------
# Final Plot
# --------------------------------------------------
plt.figure(figsize=(8, 5))
sns.regplot(x='Attendance', y='Previous_Scores', data=df, scatter_kws={'alpha': 0.4})
plt.title('Attendance vs Previous Scores')
st.pyplot(plt)
plt.clf()
