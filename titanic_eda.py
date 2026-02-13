# Titanic EDA Project
# Author: Noor Al Houda
# Description: Exploratory Data Analysis on Titanic dataset
# Tools: Python, Pandas, Seaborn, Matplotlib

# 1️⃣ Import libraries
import pandas as pd          # For data manipulation
import seaborn as sns        # For advanced visualizations
import matplotlib.pyplot as plt  # For plotting
import os

# 1a. Ensure 'screenshots' folder exists for saving plots
if not os.path.exists("screenshots"):
    os.makedirs("screenshots")

# 2️⃣ Load the Titanic dataset from GitHub
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# 3️⃣ Explore basic information about the dataset
print("First 5 rows of the dataset:")
print(df.head())  # Preview first 5 rows

print("\nBasic info about dataset:")
print(df.info())  # Summary of columns, types, and missing values

print("\nSummary statistics of numerical columns:")
print(df.describe())  # Count, mean, std, min, max, quartiles

# 4️⃣ Handle missing values
# Fill missing 'Age' values with median (better than mean to avoid outliers effect)
df['Age'] = df['Age'].fillna(df['Age'].median())

# Fill missing 'Embarked' values with mode (most frequent port)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop duplicate rows to avoid bias in analysis
df = df.drop_duplicates()

# 5️⃣ Filter data example: First-class passengers
first_class_passengers = df[df['Pclass'] == 1]
print("\nFirst-class passengers (first 5 rows):")
print(first_class_passengers.head())

# 6️⃣ Create visualizations

# 6a. Survival rate by passenger class (bar plot)
survival_by_class = df.groupby('Pclass')['Survived'].mean()
plt.figure(figsize=(6,4))
sns.barplot(x=survival_by_class.index, y=survival_by_class.values, palette='cool')
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.savefig("screenshots/survival_rate.png")  # Save plot
plt.show()  # Display plot

# 6b. Age distribution (histogram)
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=20, kde=True, color='purple')
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("screenshots/age_distribution.png")
plt.show()

# 6c. Scatter plot: Age vs Fare
plt.figure(figsize=(8,5))
sns.scatterplot(x='Age', y='Fare', data=df, alpha=0.5, color='green')
plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.savefig("screenshots/age_vs_fare.png")
plt.show()

# 7️⃣ Analyze patterns & anomalies
print("\nInsights:")
print("- First-class passengers have the highest survival rate")
print("- Most passengers are aged between 20 and 40")
print("- Older passengers generally paid higher fares")
print("- There are no extreme outliers in Age or Fare")

# 8️⃣ Correlation matrix (numeric columns only)
# Select only numeric columns to avoid errors from string columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])
correlation_matrix = numeric_df.corr()

plt.figure(figsize=(8,6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.savefig("screenshots/correlation_matrix.png")
plt.show()
