# Dataset url: https://www.kaggle.com/datasets/mirzayasirabdullah07/cloud-service-outage-dataset
#By Aidan Gonzales and Mauricio Ferreyra Ruiz 

#importing necessary libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder 
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
# Load Dataset
df=pd.read_csv('cloud_outages_dataset.csv')
#feature engineering
df1=df.copy()
#dropping columns that are not needed for the model
# Keep columns that are usable at prediction time and remove metadata/noise fields.
df1.drop([
	'incident_id', 'region', 'start_time', 'end_time', 'duration_minutes',
	'root_cause_description', 'number_of_customers_affected', 'estimated_revenue_loss_usd',
	'region_impact_score', 'service_impact_score', 'ticket_count',
	'ticket_response_time_minutes', 'ticket_resolution_time_minutes',
	'monitoring_alerts_triggered', 'number_of_engineers_involved',
	'status_page_update_count', 'user_feedback_score', 'post_mortem_link', 'notes', 'detection_method',
], axis=1, inplace=True)
#encoding categorical variables
le=LabelEncoder()
# Convert binary Yes/No style columns into numeric values for model compatibility.
df1['post_mortem_completed']=le.fit_transform(df1['post_mortem_completed'])
df1['scheduled_maintenance_conflict']=le.fit_transform(df1['scheduled_maintenance_conflict'])
df1['patch_applied']=le.fit_transform(df1['patch_applied'])
df1['backup_system_triggered']=le.fit_transform(df1['backup_system_triggered'])
#splitting dataset into features and target variable

# Step 2: Use df1 as our dataset
# df1 already exists above and contains our cloud outage data.

print("=== STEP 2: Our Dataset (Cloud Outages) ===")
# Quick preview confirms columns/types after cleanup.
print(df1.head())
print()
print(f"Total incidents: {len(df1)}")
print("Severity counts:")
# Class distribution helps spot imbalance before training.
print(df1["severity"].value_counts())
print()

# Step 3: Convert text categories to numbers
# Machine learning models need NUMBERS, not words!

# Create a separate encoder for each column
# (Each column has its own set of categories)
# Separate encoders preserve each column's own label mapping.
encoder_cloud_provider      = LabelEncoder()
encoder_service             = LabelEncoder()
encoder_service_subtype     = LabelEncoder()
encoder_status              = LabelEncoder()
encoder_root_cause_category = LabelEncoder()
encoder_mitigation_action   = LabelEncoder()
encoder_is_recurrent_issue  = LabelEncoder()
encoder_external_factors    = LabelEncoder()
encoder_label               = LabelEncoder()

# fit_transform: learn the categories AND convert to numbers
# Fill missing text with fallback values so encoding never fails on nulls.
df1["cloud_provider"]      = encoder_cloud_provider.fit_transform(df1["cloud_provider"].fillna("Unknown"))
df1["service"]             = encoder_service.fit_transform(df1["service"].fillna("Unknown"))
df1["service_subtype"]     = encoder_service_subtype.fit_transform(df1["service_subtype"].fillna("Unknown"))
df1["status"]              = encoder_status.fit_transform(df1["status"].fillna("Unknown"))
df1["root_cause_category"] = encoder_root_cause_category.fit_transform(df1["root_cause_category"].fillna("Unknown"))
df1["mitigation_action"]   = encoder_mitigation_action.fit_transform(df1["mitigation_action"].fillna("Unknown"))
df1["is_recurrent_issue"]  = encoder_is_recurrent_issue.fit_transform(df1["is_recurrent_issue"].fillna("Unknown"))
df1["external_factors"]    = encoder_external_factors.fit_transform(df1["external_factors"].fillna("None"))
df1["severity"]            = encoder_label.fit_transform(df1["severity"].fillna("Unknown"))

print("=== STEP 3: After converting words to numbers ===")
# Show encoded sample values so category-to-number conversion is visible.
print(df1[["cloud_provider", "service", "status", "severity"]].head())
print()

# Step 4: Split data into inputs (X) and output (y)
# X = the features the model uses to make a decision
# y = the correct answer we want the model to predict
# Keep this feature list identical wherever new records are predicted.

X = df1[[
	"cloud_provider",
	"service",
	"service_subtype",
	"status",
	"root_cause_category",
	"mitigation_action",
	"post_mortem_completed",
	"is_recurrent_issue",
	"external_factors",
	"scheduled_maintenance_conflict",
	"patch_applied",
	"backup_system_triggered",
]]
y = df1["severity"]

# Split once so the test set stays unseen during training.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train the Naive Bayes model
# CategoricalNB is best for data with distinct categories

model = CategoricalNB()
# Learn conditional probabilities for each severity class from training data.
model.fit(X_train, y_train)

print("=== STEP 5: Model trained on outage data! ===")
print()

# Step 5b: Evaluate the model

# Run inference on held-out test records only.
y_pred = model.predict(X_test)

# Compute summary metrics and decode class ids back to readable labels.
accuracy = accuracy_score(y_test, y_pred)
classes_sorted = sorted(y_test.unique())
class_names = encoder_label.inverse_transform(classes_sorted)

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)
print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
print(f"\nClassification Report:")
# Precision/recall/F1 per class reveal where errors concentrate.
print(
    classification_report(
        y_test,
        y_pred,
        labels=classes_sorted,
        target_names=class_names,
    )
)
print("=" * 60)

# Step 6: Predict for new outage incidents

new_incidents = [
	# Example incident 1: seeded from existing row for realistic encoded values.
	{
		"cloud_provider": int(df1.iloc[0]["cloud_provider"]),
		"service": int(df1.iloc[0]["service"]),
		"service_subtype": int(df1.iloc[0]["service_subtype"]),
		"status": int(df1.iloc[0]["status"]),
		"root_cause_category": int(df1.iloc[0]["root_cause_category"]),
		"mitigation_action": int(df1.iloc[0]["mitigation_action"]),
		"post_mortem_completed": int(df1.iloc[0]["post_mortem_completed"]),
		"is_recurrent_issue": int(df1.iloc[0]["is_recurrent_issue"]),
		"external_factors": int(df1.iloc[0]["external_factors"]),
		"scheduled_maintenance_conflict": int(df1.iloc[0]["scheduled_maintenance_conflict"]),
		"patch_applied": int(df1.iloc[0]["patch_applied"]),
		"backup_system_triggered": int(df1.iloc[0]["backup_system_triggered"]),
	},
	# Example incident 2
	{
		"cloud_provider": int(df1.iloc[1]["cloud_provider"]),
		"service": int(df1.iloc[1]["service"]),
		"service_subtype": int(df1.iloc[1]["service_subtype"]),
		"status": int(df1.iloc[1]["status"]),
		"root_cause_category": int(df1.iloc[1]["root_cause_category"]),
		"mitigation_action": int(df1.iloc[1]["mitigation_action"]),
		"post_mortem_completed": int(df1.iloc[1]["post_mortem_completed"]),
		"is_recurrent_issue": int(df1.iloc[1]["is_recurrent_issue"]),
		"external_factors": int(df1.iloc[1]["external_factors"]),
		"scheduled_maintenance_conflict": int(df1.iloc[1]["scheduled_maintenance_conflict"]),
		"patch_applied": int(df1.iloc[1]["patch_applied"]),
		"backup_system_triggered": int(df1.iloc[1]["backup_system_triggered"]),
	},
	# Example incident 3
	{
		"cloud_provider": int(df1.iloc[2]["cloud_provider"]),
		"service": int(df1.iloc[2]["service"]),
		"service_subtype": int(df1.iloc[2]["service_subtype"]),
		"status": int(df1.iloc[2]["status"]),
		"root_cause_category": int(df1.iloc[2]["root_cause_category"]),
		"mitigation_action": int(df1.iloc[2]["mitigation_action"]),
		"post_mortem_completed": int(df1.iloc[2]["post_mortem_completed"]),
		"is_recurrent_issue": int(df1.iloc[2]["is_recurrent_issue"]),
		"external_factors": int(df1.iloc[2]["external_factors"]),
		"scheduled_maintenance_conflict": int(df1.iloc[2]["scheduled_maintenance_conflict"]),
		"patch_applied": int(df1.iloc[2]["patch_applied"]),
		"backup_system_triggered": int(df1.iloc[2]["backup_system_triggered"]),
	},
]

print("=== STEP 6: Predictions for new incidents ===")
print()

# Iterate through each sample outage and print model confidence by class.
for incident in new_incidents:
	# Build a single-row DataFrame in exactly the same feature order as training X.
	single_input = pd.DataFrame([[
		incident["cloud_provider"],
		incident["service"],
		incident["service_subtype"],
		incident["status"],
		incident["root_cause_category"],
		incident["mitigation_action"],
		incident["post_mortem_completed"],
		incident["is_recurrent_issue"],
		incident["external_factors"],
		incident["scheduled_maintenance_conflict"],
		incident["patch_applied"],
		incident["backup_system_triggered"],
	]], columns=X.columns)

	# Predict class id and per-class probabilities, then decode label text.
	prediction = model.predict(single_input)[0]
	probability = model.predict_proba(single_input)[0]

	result = encoder_label.inverse_transform([prediction])[0]

	print(
		f"Incident: Provider={incident['cloud_provider']}, "
		f"Service={incident['service']}, Status={incident['status']}"
	)
	print(f"  --> Predicted severity: {result}")
	# Probability vector order matches encoder_label.classes_.
	for idx, label_name in enumerate(encoder_label.classes_):
		print(f"  --> Probability {label_name}: {probability[idx]*100:.1f}%")
	print()


# Step 7: Interactive prediction — enter your own incident

def predict_severity():
	# Repeatedly accept user inputs until they decide to stop.
    while True:
        try:
			# Input values are encoded integer ids shown in each prompt list.
            cloud_provider = int(input(f"Enter Cloud Provider {list(enumerate(encoder_cloud_provider.classes_))}: "))
            service = int(input(f"Enter Service {list(enumerate(encoder_service.classes_))}: "))
            service_subtype = int(input(f"Enter Service Subtype {list(enumerate(encoder_service_subtype.classes_))}: "))
            status = int(input(f"Enter Status {list(enumerate(encoder_status.classes_))}: "))
            root_cause_category = int(input(f"Enter Root Cause Category {list(enumerate(encoder_root_cause_category.classes_))}: "))
            mitigation_action = int(input(f"Enter Mitigation Action {list(enumerate(encoder_mitigation_action.classes_))}: "))
            post_mortem_completed = int(input("Enter Post Mortem Completed (0 for No, 1 for Yes): "))
            is_recurrent_issue = int(input(f"Enter Is Recurrent Issue {list(enumerate(encoder_is_recurrent_issue.classes_))}: "))
            external_factors = int(input(f"Enter External Factors {list(enumerate(encoder_external_factors.classes_))}: "))
            scheduled_maintenance_conflict = int(input("Enter Scheduled Maintenance Conflict (0 for No, 1 for Yes): "))
            patch_applied = int(input("Enter Patch Applied (0 for No, 1 for Yes): "))
            backup_system_triggered = int(input("Enter Backup System Triggered (0 for No, 1 for Yes): "))

            #input validation (check for negative values)
            if any(value < 0 for value in [cloud_provider, service, service_subtype, status, root_cause_category,
                                           mitigation_action, post_mortem_completed, is_recurrent_issue,
                                           external_factors, scheduled_maintenance_conflict, patch_applied,
                                           backup_system_triggered]):
                print("Please enter non-negative values for all fields.")
                continue

						# Package interactive inputs into model-ready columns matching X.
            new_incident_data = pd.DataFrame([[cloud_provider, service, service_subtype, status,
                                               root_cause_category, mitigation_action, post_mortem_completed,
                                               is_recurrent_issue, external_factors, scheduled_maintenance_conflict,
                                               patch_applied, backup_system_triggered]],
                                             columns=X.columns)
            prediction = model.predict(new_incident_data)[0]
            result = encoder_label.inverse_transform([prediction])[0]

			# Return human-readable severity instead of encoded numeric id.
            print(f"Predicted Severity: {result}")

            another_incident = input("Do you want to predict for another incident? (yes/no): ")
            if another_incident.lower() != 'yes':
                break
        except ValueError:
            print("Invalid input. Please enter the correct data types for each field.")

predict_severity()

#The point of this CategoricalNB Nayes Bayes model is to predict the severity of a cloud service outage based on various categorical features such as cloud provider, service type, status, root cause category, mitigation action, and other factors.
#The use of this model can be in a cloud service provider's incident management system to quickly assess the likely severity of new outages based on historical patterns, which can help prioritize response efforrts and where to put resources.



