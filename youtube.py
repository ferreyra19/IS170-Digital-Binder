# IS170 Lab 1 Feature Engineering (YouTube Data Set)
# Mauricio Ferreyra-Ruiz, David Beas

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Load the Data Set
df = pd.read_csv('top-300-youtube-channels.csv')

# Check for missing values
print("Initial Missing Values:")
print(df.isnull().sum())

# Since 'Genre' is words, we must convert it to numbers for the model
le = LabelEncoder()
df['Genre'] = le.fit_transform(df['Genre'])

# Checking for hidden zeros (Like channels with 0 views or uploads)
columns_to_fix = ['Subscriber_Count', 'Video_Views', 'Video_Count']
for c in columns_to_fix:
    df[c] = df[c].replace(0, np.nan)
    df[c] = df[c].fillna(df[c].mean())

# Normalization
scaler = MinMaxScaler()

# Scale the counts so the 200M subscribers don't take over the video count (T series at 1)
feature_cols = ['Subscriber_Count', 'Video_Views', 'Video_Count']
df[feature_cols] = scaler.fit_transform(df[feature_cols])

# Column Manipulation
# In this dataset, 'Genre' acts as our Category
cols = [c for c in df.columns if c != "Genre"] + ["Genre"]
df = df[cols]

# PRINT TO SEE THE FINAL DATA
print("\nFinal YouTube Engineered Data:")
print(df.head())