# Dataset Url: https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset
# By Navpreet Kloy, Aidan Gonzales, Mauricio Ferreyra-Ruiz


import xgboost as xgb
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np 
# Loading the dataset
# Dropping and renaming columns for clarity and relevance to the model
df=pd.read_csv('alzheimers_disease_data.csv')
df1=df.copy()
df1.drop(['Ethnicity','CholesterolLDL','CholesterolHDL','CholesterolTriglycerides','MMSE','DoctorInCharge'],axis=1,inplace=True)
renamecolumns={'Alcoholconsumption':'AlcoholConsumptionPerWeek','PhysicalActivity': 'PhysicalActivityPerWeek','SleepQuality':'SleepQualityPerNight'}


# Load and prepare the data 


# Extract features (X) and target labels (y)
feature_cols = [
    'Age', 'Gender', 'EducationLevel', 'BMI', 'Smoking',
    'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 'SleepQuality',
    'FamilyHistoryAlzheimers', 'CardiovascularDisease', 'Diabetes', 'Depression',
    'HeadInjury', 'Hypertension', 'SystolicBP', 'DiastolicBP', 'CholesterolTotal',
    'ADL', 'FunctionalAssessment', 'MemoryComplaints', 'BehavioralProblems',
    'Confusion', 'Disorientation', 'PersonalityChanges', 'DifficultyCompletingTasks',
    'Forgetfulness'
]
X = df1[feature_cols].values # all feature columns                  
y = df1['Diagnosis'].values  # target = Alzheimer's diagnosis (0 or 1)              

print("=" * 70)
print("ORIGINAL DATASET INFO")
print("=" * 70)
print(f"Total samples: {len(df1)}")
print(f"\nFirst 5 rows:")
print(df1.head())
print(f"\nClass distribution:")
print(df1['Diagnosis'].value_counts().sort_index())
print(f"\nClass 0 (No Alzheimer's): {sum(y == 0)} samples")
print(f"Class 1 (Alzheimer's):    {sum(y == 1)} samples")


# Split the data into training and testing sets


# Split: 70% for training, 30% for testing
# random_state ensures reproducibility 
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,       # 30% for testing
    random_state=42,     # Random seed for reproducibility
    stratify=y           # Maintain class proportions in both sets
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Testing set size:  {len(X_test)}")


# Create and train the XGBoost model


# Initialize XGBoost Classifier with simple parameters
model = xgb.XGBClassifier(
    max_depth=3,                       # Maximum depth of each tree
    n_estimators=50,                   # Number of boosting rounds
    learning_rate=0.1,                 # Step size shrinkage
    objective='binary:logistic',       # Binary classification
    random_state=42,                   # For reproducibility
    eval_metric='logloss'              # Evaluation metric during training
)

print("\n" + "=" * 70)
print("TRAINING THE MODEL")
print("=" * 70)
print("Model parameters:")
print(f"  - Max tree depth: {model.max_depth}")
print(f"  - Number of trees: {model.n_estimators}")
print(f"  - Learning rate: {model.learning_rate}")

# Train the model
model.fit(X_train, y_train)
print("✓ Training complete!")


# Make predictions and evaluate the model   


# Predict on training data 
y_train_pred = model.predict(X_train)

# Predict on test data 
y_test_pred = model.predict(X_test)

# Get probability predictions 
y_test_proba = model.predict_proba(X_test)

# The point of this XGBM model is to predict the probability of Alzheimer's diagnosis yes or no, based on the features of Age, Gender, EducationLevel, BMI, Smoking, AlcoholConsumption, PhysicalActivity, DietQuality, SleepQuality, FamilyHistoryAlzheimers, CardiovascularDisease, Diabetes, Depression, HeadInjury, Hypertension, SystolicBP, DiastolicBP, CholesterolTotal, ADL, FunctionalAssessment, MemoryComplaints, BehavioralProblems, Confusion, Disorientation, PersonalityChanges, DifficultyCompletingTasks and Forgetfulness.
# The main purpose of this model is to know what features are most important in predicting Alzheimer's diagnosis, and to be able to predict the probability of a patient having Alzheimer's based on their features. 
# This can be used to help doctors and patients make informed decisions about their health, and to identify potential risk factors for Alzheimer's disease.