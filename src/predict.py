import joblib
import numpy as np
import pandas as pd

feature_names = [
    'X_Minimum', 'Y_Minimum', 'Minimum_of_Luminosity', 'Maximum_of_Luminosity',
    'Length_of_Conveyer', 'TypeOfSteel_A300', 'Steel_Plate_Thickness', 'Edges_Index',
    'Empty_Index', 'Square_Index', 'Outside_X_Index', 'Edges_X_Index', 'Edges_Y_Index',
    'Outside_Global_Index', 'Orientation_Index', 'Luminosity_Index', 'SigmoidOfAreas'
]

class_names = ['Bumps', 'Dirtiness', 'K_Scatch', 'Other_Faults', 'Pastry', 'Stains', 'Z_Scratch']

model_options = {
    "1": ("Gradient Boosting", "../models/best_gb.pkl"),
    "2": ("Random Forest", "../models/best_rf.pkl"),
    "3": ("SVM", "../models/best_svm.pkl"),
    "4": ("Logistic Regression", "../models/best_lr.pkl"),
}


def load_model(model_path):
    model = joblib.load(model_path)
    return model


def predict(sample, model):
    sample_df = pd.DataFrame([sample], columns=feature_names)
    prediction = model.predict(sample_df)
    print(f"Predicted defect class: {prediction[0]}")
    return prediction[0]

if __name__ == "__main__":
    print("Select a model:")
    print("1. Gradient Boosting")
    print("2. Random Forest")
    print("3. SVM")
    print("4. Logistic Regression")

    choice = input("Enter your choice (1-4): ").strip()

    if choice not in model_options:
        print("Invalid choice. Defaulting to Gradient Boosting.")
        choice = "1"

    model_name, model_path = model_options[choice]
    print(f"Loading in the model: {model_name}")

    model = load_model(model_path)

    # Fill in the 17 feature values in the correct order before running
    # Order: X_Minimum, Y_Minimum, Minimum_of_Luminosity, Maximum_of_Luminosity,
    #        Length_of_Conveyer, TypeOfSteel_A300, Steel_Plate_Thickness, Edges_Index,
    #        Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index,
    #        Outside_Global_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas

    #to test I will use a random sample from our test data
    #the actual class is: Other_faults
    sample = [1538.0, 789340.0, 77.0, 110.0, 1652.0, 1.0, 80.0, 0.1247, 0.2424, 0.9167, 0.0067, 0.8461, 1.0, 1.0, 0.0833, -0.2611, 0.2432]

    predict(sample, model)
