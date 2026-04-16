import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def build_industrial_training_kit():
    # --- 1. Load the Dataset ---
    # Features: Sepal Length/Width, Petal Length/Width (all in cm)
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names) # Features (The Input)
    y = iris.target # Labels (The Answer: 0, 1, or 2)

    print("--- [Step 1] Dataset Loaded ---")
    print(f"Features being analyzed: {iris.feature_names}")
    print(f"Sample data shape: {X.shape} (150 flowers total)\n")

    # --- 2. Data Preprocessing & Splitting ---
    # We use 80% of data to 'teach' the model and 20% to 'test' it.
    # random_state=42 ensures the split is the same every time you run it.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- 3. Initialize & Train the Model ---
    # Logistic Regression finds the 'decision boundary' between species.
    # max_iter=200 gives the solver enough time to converge on a solution.
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    print("--- [Step 2] Training Complete ---\n")

    # --- 4. Evaluate Performance ---
    # We ask the model to predict the species for the 20% it has never seen.
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print(f"--- [Step 3] Performance Results ---")
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nDetailed Breakdown (Classification Report):")
    # This shows Precision and Recall for each of the 3 species
    print(classification_report(y_test, predictions, target_names=iris.target_names))

    # --- 5. Make a Live Prediction ---
    # Simulating a new flower found in the wild
    
    new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
    prediction_idx = model.predict(new_flower)
    result = iris.target_names[prediction_idx[0]]
    
    print(f"--- [Step 4] Manual Prediction ---")
    print(f"Input Measurements: {new_flower.tolist()}")
    print(f"Result: This flower is classified as a '{result.capitalize()}'")

if __name__ == "__main__":
    build_industrial_training_kit()