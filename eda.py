import pandas as pd

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# First 5 rows
print(df.head())

# Dataset information
print("\nDataset Info:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistics:")
print(df.describe())

import matplotlib.pyplot as plt
import seaborn as sns

# Survival Count Plot
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

# Age Distribution Plot
plt.figure(figsize=(6,4))
sns.histplot(df['Age'].dropna(), bins=20)
plt.title("Age Distribution")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()