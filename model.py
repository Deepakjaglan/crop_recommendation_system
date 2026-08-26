import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

# 1️⃣ Load Dataset
data = pd.read_csv("Crop_recommendation.csv")
print(f"Dataset Loaded Successfully! Shape: {data.shape}")

# 2️⃣ Check for missing values
if data.isnull().sum().any():
    print("Missing values detected:\n", data.isnull().sum())
else:
    print("No missing values detected.")

# 3️⃣ Feature & Target Split
X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = data['crop']

# 4️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=50, stratify=y
)
print(f"Training Samples: {len(X_train)}, Testing Samples: {len(X_test)}")


# -----------------------------------------------------------
# 5️⃣ MODEL DEFINITIONS (3 MODELS)
# -----------------------------------------------------------

models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=30,
        max_depth=2,
        min_samples_split=15,
        min_samples_leaf=8,
        max_features=2,
        criterion="entropy",
        random_state=42
    ),

    "DecisionTree": DecisionTreeClassifier(
        max_depth=5,
        criterion="entropy",
        random_state=42
    ),

    "LogisticRegression": LogisticRegression(
        max_iter=2000,
        multi_class="multinomial",
        solver="lbfgs"
    )
}

results = {}

# -----------------------------------------------------------
# 6️⃣ TRAIN + EVALUATE ALL MODELS
# -----------------------------------------------------------

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')

    results[name] = {
        "model": model,
        "accuracy": acc * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100
    }

    print(f"{name} Accuracy: {acc:.4f}")


# -----------------------------------------------------------
# 7️⃣ COMPARE ACCURacies GRAPH
# -----------------------------------------------------------

plt.figure(figsize=(8,5))
plt.bar(results.keys(), [results[m]["accuracy"] for m in results], color=['#3498db', '#2ecc71', '#9b59b6'])
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")

for i, (name, metrics) in enumerate(results.items()):
    plt.text(i, metrics["accuracy"] + 1, f"{metrics['accuracy']:.2f}%", ha='center')

plt.ylim(0, 110)
plt.show()


# -----------------------------------------------------------
# 8️⃣ RandomForest Confusion Matrix (Main Model)
# -----------------------------------------------------------

best_model = models["RandomForest"]     # using RF as main model
y_test_pred = best_model.predict(X_test)

plt.figure(figsize=(10,7))
sns.heatmap(confusion_matrix(y_test, y_test_pred, labels=y.unique()),
            annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - RandomForest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# -----------------------------------------------------------
# 9️⃣ Feature Importance (Only RF)
# -----------------------------------------------------------

plt.figure(figsize=(8,5))
sns.barplot(x=best_model.feature_importances_, y=X.columns, palette='viridis')
plt.title("Feature Importance (RandomForest)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()


# -----------------------------------------------------------
# 🔟 Correct vs Incorrect (RandomForest)
# -----------------------------------------------------------

correct = np.sum(y_test_pred == y_test)
incorrect = np.sum(y_test_pred != y_test)

plt.figure(figsize=(6,4))
plt.bar(['Correct', 'Incorrect'], [correct, incorrect], color=['#2ecc71', '#e74c3c'])
plt.title("Prediction Summary - RandomForest")
plt.ylabel("Count")
plt.show()


# -----------------------------------------------------------
# 1️⃣1️⃣ Save the BEST MODEL (RandomForest)
# -----------------------------------------------------------

with open("crop_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("\nModel saved successfully. Deployment ready!")
