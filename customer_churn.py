import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. DATA LOADING
print("\nLoading Telco Customer Churn Dataset...")
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print(f"\nDataset Shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")

# 2. INITIAL DATA EXPLORATION
print("\nFIRST 5 ROWS:")
print(df.head())

print("\n\nDATA TYPES:")
print(df.dtypes)

print("\n\nMISSING VALUES:")
print(df.isnull().sum())

print("\n\nBASIC STATISTICS:")
print(df.describe())

print("\n\nCHURN DISTRIBUTION:")
print(df['Churn'].value_counts())
print(f"\nChurn Rate: {df['Churn'].value_counts(normalize=True)['Yes']*100:.2f}%")

# 3. DATA CLEANING
print("\nDATA CLEANING...")

# Handle TotalCharges (sometimes stored as object with spaces)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing TotalCharges with 0 (likely new customers)
df['TotalCharges'].fillna(0, inplace=True)

# Remove customerID as it's not useful for modeling
df_clean = df.drop('customerID', axis=1)

print(f"Missing values after cleaning: {df_clean.isnull().sum().sum()}")

# 4. FEATURE ENGINEERING
print("\nFEATURE ENGINEERING...")

# Create tenure groups
df_clean['tenure_group'] = pd.cut(df_clean['tenure'], 
                                   bins=[0, 12, 24, 48, 72],
                                   labels=['0-1 year', '1-2 years', '2-4 years', '4+ years'])

# Calculate average monthly charges
df_clean['avg_monthly_charges'] = df_clean['TotalCharges'] / (df_clean['tenure'] + 1)

# Create service usage score (number of services subscribed)
services = ['PhoneService', 'InternetService', 'OnlineSecurity', 
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 
            'StreamingTV', 'StreamingMovies']

df_clean['num_services'] = 0
for service in services:
    df_clean['num_services'] += (df_clean[service] == 'Yes').astype(int)

# Flag for high-value customers
df_clean['high_value_customer'] = (df_clean['MonthlyCharges'] > df_clean['MonthlyCharges'].median()).astype(int)

print("\nNew features created:")
print("- tenure_group")
print("- avg_monthly_charges")
print("- num_services")
print("- high_value_customer")

# 5. ENCODING CATEGORICAL VARIABLES
print("\n\nENCODING CATEGORICAL VARIABLES...")

# Binary columns (Yes/No)
binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
for col in binary_cols:
    df_clean[col] = df_clean[col].map({'Yes': 1, 'No': 0})

# Gender
df_clean['gender'] = df_clean['gender'].map({'Male': 1, 'Female': 0})

# Categorical columns for one-hot encoding
categorical_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 
                   'OnlineBackup', 'DeviceProtection', 'TechSupport',
                   'StreamingTV', 'StreamingMovies', 'Contract', 
                   'PaymentMethod', 'tenure_group']

df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)

print(f"\nFinal dataset shape: {df_encoded.shape}")
print(f"\nTotal features: {df_encoded.shape[1]}")

# 6. TRAIN-TEST SPLIT
print("\n\nSPLITTING DATA...")

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"Train churn rate: {y_train.mean()*100:.2f}%")
print(f"Test churn rate: {y_test.mean()*100:.2f}%")

# 7. FEATURE SCALING
print("\n\nSCALING FEATURES...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for easier handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

print("Features scaled successfully!")

# 8. SAVE PROCESSED DATA
print("\n\nSAVING PROCESSED DATA...")

X_train_scaled.to_csv('X_train.csv', index=False)
X_test_scaled.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

# Save the scaler and feature names for later use
import pickle
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Processed data saved successfully!")
print("\nFiles created:")
print("- X_train.csv")
print("- X_test.csv")
print("- y_train.csv")
print("- y_test.csv")
print("- scaler.pkl")

print("\nDATA PREPROCESSING COMPLETE!")
