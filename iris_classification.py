import pandas as pd
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

CONFUSION_DIR = OUTPUT_DIR / "confusion_matrices"
REPORT_DIR = OUTPUT_DIR / "classification_reports"

DATA_DIR.mkdir(exist_ok=True)
CONFUSION_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# PART 1: IRIS FLOWER CLASSIFICATION
# ==========================================

print("\n========== IRIS FLOWER CLASSIFICATION ==========")


# Step 1: Load Iris dataset

data = load_iris()

X = data.data
y = data.target

print("\nDataset Shape:", X.shape)

print("\nInput Features:")
print(data.feature_names)

print("\nTarget Classes:")
print(data.target_names)

print("\nFirst Five Input Records:")
print(X[:5])

print("\nFirst Five Target Values:")
print(y[:5])


# Step 2: Stratified Train/Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# Step 3: Define Classification Models

models = {

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# Step 4: Train and Evaluate Models

results = []

print("\n========== MODEL EVALUATION ==========")

for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    print("\nConfusion Matrix:")
    print(cm)

    cm_df = pd.DataFrame(
        cm,
        index=data.target_names,
        columns=data.target_names
    )

    cm_df.to_csv(
        CONFUSION_DIR /
        f"{name.lower().replace(' ', '_')}.csv"
    )

    # Classification Report
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=data.target_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    with open(
        REPORT_DIR /
        f"{name.lower().replace(' ', '_')}.txt",
        "w"
    ) as file:
        file.write(report)

    # Store accuracy
    results.append({
        "Model": name,
        "Accuracy": accuracy
    })


# Step 5: Compare Models

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "model_accuracy.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

best_accuracy = results_df["Accuracy"].max()

best_models = results_df[
    results_df["Accuracy"] == best_accuracy
]["Model"].tolist()

print("\nBest Model(s) on this split:", best_models)
print("Best Accuracy:", round(best_accuracy, 4))


# Step 6: Iris Observations

print("\n========== IRIS OBSERVATIONS ==========")

print("1. KNN uses nearby data points for classification.")
print("2. Decision Tree uses decision rules.")
print("3. Random Forest combines multiple decision trees.")
print("4. All models use the same train/test split.")
print("5. Results may vary with different splits and parameters.")
print("6. The best model here is not necessarily best on every dataset.")


# ==========================================
# PART 2: STUDENT PASS/FAIL EXTENSION
# ==========================================

print("\n========== STUDENT PASS/FAIL CLASSIFICATION ==========")

STUDENT_PATH = DATA_DIR / "student_performance.csv"

if not STUDENT_PATH.exists():

    print("\nStudent CSV not found.")
    print("Skipping student extension.")

else:

    student_df = pd.read_csv(STUDENT_PATH)

    required_columns = [
        "StudyHours",
        "Attendance",
        "AssignmentScore",
        "Pass"
    ]

    if not all(
        column in student_df.columns
        for column in required_columns
    ):

        print("\nRequired student CSV columns are missing.")

    elif student_df.empty:

        print("\nStudent dataset is empty. Extension skipped.")

    elif student_df[required_columns].isnull().any().any():

        print("\nMissing values found. Please clean the CSV first.")

    elif not set(student_df["Pass"].unique()).issubset({0, 1}):

        print("\nPass column must contain only 0 and 1.")

    elif student_df["Pass"].nunique() != 2:

        print("\nDataset must contain both Pass and Fail classes.")

    else:

        # Input features and target
        student_X = student_df[
            ["StudyHours", "Attendance", "AssignmentScore"]
        ]

        student_y = student_df["Pass"]

        print("\nStudent Dataset:")
        print(student_df.head())

        print("\nDataset Shape:", student_df.shape)

        try:

            # Stratified split
            student_X_train, student_X_test, student_y_train, student_y_test = train_test_split(
                student_X,
                student_y,
                test_size=0.2,
                random_state=42,
                stratify=student_y
            )

            student_models = {

                "KNN": make_pipeline(
                    StandardScaler(),
                    KNeighborsClassifier(n_neighbors=5)
                ),

                "Decision Tree": DecisionTreeClassifier(
                    max_depth=3,
                    random_state=42
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42
                )
            }

            student_results = []

            # Train and evaluate student models
            for name, model in student_models.items():

                model.fit(student_X_train, student_y_train)

                predictions = model.predict(student_X_test)

                accuracy = accuracy_score(
                    student_y_test,
                    predictions
                )

                cm = confusion_matrix(
                    student_y_test,
                    predictions,
                    labels=[0, 1]
                )

                report = classification_report(
                    student_y_test,
                    predictions,
                    labels=[0, 1],
                    target_names=["Fail", "Pass"],
                    zero_division=0
                )

                print("\nModel:", name)
                print("Accuracy:", round(accuracy, 4))

                print("\nConfusion Matrix:")
                print(cm)

                print("\nClassification Report:")
                print(report)

                student_results.append({
                    "Model": name,
                    "Accuracy": accuracy
                })

                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual Fail", "Actual Pass"],
                    columns=["Predicted Fail", "Predicted Pass"]
                )

                cm_df.to_csv(
                    OUTPUT_DIR /
                    f"student_{name.lower().replace(' ', '_')}_confusion.csv"
                )

                with open(
                    OUTPUT_DIR /
                    f"student_{name.lower().replace(' ', '_')}_report.txt",
                    "w"
                ) as file:
                    file.write(report)

                # Error analysis
                false_positive = cm[0, 1]
                false_negative = cm[1, 0]

                print("False Positives:", false_positive)
                print("False Negatives:", false_negative)

            student_results_df = pd.DataFrame(student_results)

            student_results_df.to_csv(
                OUTPUT_DIR / "student_model_accuracy.csv",
                index=False
            )

            print("\nStudent Model Comparison:")
            print(student_results_df.to_string(index=False))

            print("\nStudent Error Analysis:")
            print("False Positive: Actual Fail predicted as Pass.")
            print("False Negative: Actual Pass predicted as Fail.")
            print("Both errors require careful consideration.")

        except ValueError as error:

            print("\nStudent dataset cannot be split or trained:")
            print(error)


# ==========================================
# PART 3: COMMON MISTAKES TO AVOID
# ==========================================

print("\n========== COMMON MISTAKES TO AVOID ==========")

print("1. Do not repeatedly tune using the test set.")
print("2. Do not scale the full dataset before splitting.")
print("3. Do not depend on accuracy alone for imbalanced data.")
print("4. Choose K and tree depth using validation.")
print("5. Compare models using the same test split.")
print("6. Feature importance does not prove causation.")
print("7. A tiny demo dataset does not prove real-world accuracy.")


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\n========== PROJECT COMPLETED ==========")

print("Iris dataset loaded successfully.")
print("Model comparison completed.")
print("Evaluation reports saved.")
print("Confusion matrices saved.")
print("Check the outputs folder.")
