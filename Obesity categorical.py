#dataset url:https://www.kaggle.com/datasets/sujithmandala/obesity-classification-dataset
#By Aidan Gonzales and Mauricio Ferreyra Ruiz
#importing necessary libraries
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np 
# Load the dataset
df= pd.read_csv('Obesity Classification.csv')
df1=df.copy()
#drop unnecessary columns
# Remove identifier and demographic fields not used by this version of the model.
df1.drop(['Age','ID','Gender'],axis=1,inplace=True)

# Step 2: Load the Obesity dataset
# Dataset is already loaded from CSV above.

# Build input features (X) from numeric body measurements.
# Build target labels (y) from obesity class names.
# Feature order must stay consistent for both training and future predictions.
X = df1[['Height', 'Weight', 'BMI']].values
y = df1['Label'].values
target_names = np.unique(y)

print("=== STEP 2: Dataset loaded! ===")
print(f"Total people in dataset: {len(X)}")
print(f"Measurements per person : {X.shape[1]} (Height, Weight, BMI)")
print(f"Obesity class names     : {target_names}")
print()

print("First 5 people (measurements):")
print(f"{'Height':>10} {'Weight':>10} {'BMI':>10} {'Class':>18}")
print("-" * 55)
for i in range(min(5, len(X))):
	print(f"{X[i][0]:>10.1f} {X[i][1]:>10.1f} {X[i][2]:>10.1f} {y[i]:>18}")
print()

# Step 3: Split data into TRAINING and TESTING sets

# Reserve 20% of records for unbiased testing.
# Use the remaining 80% for model learning.
# random_state makes the split repeatable so results are consistent run-to-run.
X_train, X_test, y_train, y_test = train_test_split(
	X, y,
	test_size=0.2,
	random_state=42
)

print("=== STEP 3: Data split into train and test ===")
print(f"Training people: {len(X_train)} (model learns from these)")
print(f"Testing people : {len(X_test)}  (model gets graded on these)")
print()

# Step 4: Create and TRAIN the Naive Bayes model

# Initialize Gaussian Naive Bayes for continuous numeric inputs.
# Fit model parameters using training samples only.
# During fit, the model learns class likelihood patterns from Height/Weight/BMI.
model = GaussianNB()
model.fit(X_train, y_train)

print("=== STEP 4: Model trained! ===")
print()

# Step 5: Test the model on data it has never seen

# Generate class predictions for each test example.
y_predicted = model.predict(X_test)

# Step 6: Grade the model

# Compute overall correctness as a single accuracy score.
accuracy = accuracy_score(y_test, y_predicted)

print("=== STEP 6: How accurate is our model? ===")
print(f"Accuracy: {accuracy * 100:.1f}%")
print(f"(Got {int(accuracy * len(y_test))} out of {len(y_test)} people correct)")
print()

# Build a confusion matrix to compare actual vs predicted classes.
cm = confusion_matrix(y_test, y_predicted, labels=target_names)

print("=== Confusion Matrix ===")
print("Rows = actual class, Columns = predicted class")
print(f"{'':15}" + "".join([f"{name[:12]:>14}" for name in target_names]))
print("-" * (15 + 14 * len(target_names)))
# Print each row as: true class -> counts predicted into every class.
for i, row in enumerate(cm):
	print(f"{target_names[i]:15}" + "".join([f"{value:>14}" for value in row]))
print()


# Step 7: Predict a BRAND NEW person


print("=== STEP 7: Predict a brand new person ===")
print()

new_person = [[170, 70, 24.2]]

# Predict class and confidence distribution for one new example.
# Same three-feature layout as X: [Height, Weight, BMI].
prediction = model.predict(new_person)[0]
probabilities = model.predict_proba(new_person)[0]

print("New person measurements:")
print(f"  Height: {new_person[0][0]} cm")
print(f"  Weight: {new_person[0][1]} kg")
print(f"  BMI   : {new_person[0][2]}")
print()
print(f"Prediction: {prediction.upper()}")
print()
print("Probabilities:")
for i, name in enumerate(model.classes_):
	bar = "#" * int(probabilities[i] * 30)
	print(f"  {name:12} | {bar:<30} | {probabilities[i]*100:.1f}%")




def predict_obesity_category():
	# Keep taking user input until they choose to stop.
	while True:
		try:
			# Collect one person's measurements from the keyboard.
			height = float(input("Enter Height (cm): "))
			weight = float(input("Enter Weight (kg): "))
			bmi = float(input("Enter BMI: "))

			# Input validation: check for non-negative values
			if any(value < 0 for value in [height, weight, bmi]):
				print("Please enter non-negative values for Height, Weight, and BMI.")
				continue

			# Convert user inputs into the same feature order used in training.
			new_person_data = np.array([[height, weight, bmi]])
			prediction = model.predict(new_person_data)[0]
			probabilities = model.predict_proba(new_person_data)[0]

			# Show the top class plus confidence for every possible class.
			print(f"Predicted Obesity Category: {prediction}")
			print("Class probabilities:")
			for i, name in enumerate(model.classes_):
				bar = "#" * int(probabilities[i] * 30)
				print(f"  {name:12} | {bar:<30} | {probabilities[i]*100:.1f}%")

			# Keep looping until user explicitly stops.
			another_person = input("Do you want to predict for another person? (yes/no): ")
			if another_person.lower() != 'yes':
				break
		except ValueError:
			print("Invalid input. Please enter numeric values for each field.")


predict_obesity_category()

#The point of this GaussianNB Naive Bayes model is to predict the obesity category of a person based on their height, weight and BMI. 
#This model can be used in a healthcare setting to quickly determine a person's obesity category for risk assessment and personalized health recommendations. 
#This model can also be put in a app and so indiciduals can input their own measurements to get a prediction of their obesity category and understand their health risks.


