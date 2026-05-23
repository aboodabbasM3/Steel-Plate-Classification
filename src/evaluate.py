#Importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, classification_report, roc_curve, auc, ConfusionMatrixDisplay

import shap
import lime
import lime.lime_tabular

from preprocess import run_preprocessing
from train import train_all_models

#To save the best model
import joblib

def get_best_models(lr_grid, svm_grid, rf_grid, gb_grid):
    #Lets get the best models from each algorithm
    best_svm = svm_grid.best_estimator_
    best_rf = rf_grid.best_estimator_
    best_gb = gb_grid.best_estimator_
    best_lr = lr_grid.best_estimator_

    #Saving the best  models
    joblib.dump(best_lr, '../models/best_lr.pkl')
    joblib.dump(best_svm, '../models/best_svm.pkl')
    joblib.dump(best_rf, '../models/best_rf.pkl')
    joblib.dump(best_gb, '../models/best_gb.pkl')

    return best_lr, best_svm, best_rf, best_gb


def evaluate_models(best_lr, best_svm, best_rf, best_gb, X_test, X_test_scaled, y_test):
    #Now lets evaluate all of these models on the unseen test set using metrics like accuracy, recall, precision, f1, and AUC
    models = {
        "SVM": (best_svm, X_test_scaled),
        "Random Forest": (best_rf, X_test),
        "Gradient Boosting": (best_gb, X_test),
        "Logistic Regression": (best_lr, X_test_scaled),
    }

    results = []

    for name, (model, X) in models.items():
        y_pred = model.predict(X)

        #Calculating AUC
        y_score = model.predict_proba(X)
        my_auc = roc_auc_score(y_test, y_score, multi_class="ovr", average="weighted")

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted"),
            "Recall": recall_score(y_test, y_pred, average="weighted"),
            "F1 Score": f1_score(y_test, y_pred, average="weighted"),
            "AUC": my_auc
        })

    results_df = pd.DataFrame(results)
    print(results_df.to_string())
    return models, results_df


def plot_roc_curves(models, y_test):
    classes = np.unique(y_test)
    y_test_bin = label_binarize(y_test, classes=classes)

    plt.figure(figsize=(10, 7))

    for name, (model, X) in models.items():
        y_score = model.predict_proba(X)
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=name)

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC (Multiclass)")
    plt.legend()
    plt.show()


def plot_confusion_matrices(models, y_test):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    for i, (name, (model, X)) in enumerate(models.items()):
        y_pred = model.predict(X)
        cm = confusion_matrix(y_test, y_pred)
        matrix = ConfusionMatrixDisplay(confusion_matrix=cm)
        matrix.plot(ax=axes[i], cmap="Blues", colorbar=False)
        axes[i].set_title(f"{name} Confusion Matrix")

    plt.tight_layout()
    plt.show()


def run_shap(best_lr, best_svm, best_rf, best_gb, X_test, X_test_scaled):
    #Defining the features and classes so we can see their names instead of just numbers
    feature_names = [
        'X_Minimum', 'Y_Minimum', 'Minimum_of_Luminosity', 'Maximum_of_Luminosity',
        'Length_of_Conveyer', 'TypeOfSteel_A300', 'Steel_Plate_Thickness', 'Edges_Index',
        'Empty_Index', 'Square_Index', 'Outside_X_Index', 'Edges_X_Index', 'Edges_Y_Index',
        'Outside_Global_Index', 'Orientation_Index', 'Luminosity_Index', 'SigmoidOfAreas'
    ]

    class_names = ['Bumps', 'Dirtiness', 'K_Scatch', 'Other_Faults', 'Pastry', 'Stains', 'Z_Scratch']

    #Random Forest SHAP
    shap_explainer_rf = shap.TreeExplainer(best_rf)
    shap_values_rf = shap_explainer_rf.shap_values(X_test)

    shap.summary_plot(shap_values_rf[:, :, 0], X_test, feature_names=feature_names, show=False)
    plt.title("RF SHAP Summary for Class Bumps")
    plt.show()

    shap_mean_rf = np.abs(shap_values_rf).mean(axis=(0, 2))
    plt.figure(figsize=(8, 5))
    plt.barh(feature_names, shap_mean_rf)
    plt.xlabel("Mean SHAP Value")
    plt.title("RF Global Feature Importance Across Classes")
    plt.show()

    #Logistic Regression SHAP
    shap_explainer_lr = shap.LinearExplainer(best_lr, X_test_scaled)
    shap_values_lr = shap_explainer_lr.shap_values(X_test_scaled)
    shap_values_lr_fixed = np.array(shap_values_lr).transpose(2, 0, 1)

    shap.summary_plot(shap_values_lr_fixed[0], X_test_scaled, feature_names=feature_names, show=False)
    plt.title("LR SHAP Summary for Class Bumps")
    plt.show()

    shap_mean_lr = np.abs(shap_values_lr_fixed).mean(axis=(0, 1))
    plt.figure(figsize=(8, 5))
    plt.barh(feature_names, shap_mean_lr)
    plt.xlabel("Mean SHAP Value")
    plt.title("LR Global Feature Importance Across Classes")
    plt.show()

    #Gradient Boosting SHAP (We are using KernelExplainer since the TreeExplainer doesn't support multiclass)
    background_gb = shap.kmeans(X_test, 50)
    shap_explainer_gb = shap.KernelExplainer(best_gb.predict_proba, background_gb)
    shap_values_gb = shap_explainer_gb.shap_values(X_test[:100], nsamples=100)
    shap_values_gb_fixed = np.array(shap_values_gb).transpose(2, 0, 1)

    shap.summary_plot(shap_values_gb_fixed[0], X_test[:100], feature_names=feature_names, show=False)
    plt.title("GB SHAP Summary for Class Bumps")
    plt.show()

    shap_mean_gb = np.abs(shap_values_gb_fixed).mean(axis=(0, 1))
    plt.figure(figsize=(8, 5))
    plt.barh(feature_names, shap_mean_gb)
    plt.xlabel("Mean SHAP Value")
    plt.title("GB Global Feature Importance Across Classes")
    plt.show()

    #SVM SHAP (KernelExplainer — only model-agnostic method works for SVM)
    background_svm = shap.kmeans(X_test_scaled, 50)
    shap_explainer_svm = shap.KernelExplainer(best_svm.predict_proba, background_svm)
    shap_values_svm = shap_explainer_svm.shap_values(X_test_scaled[:100], nsamples=100)
    shap_values_svm_fixed = np.array(shap_values_svm).transpose(2, 0, 1)

    shap.summary_plot(shap_values_svm_fixed[0], X_test_scaled[:100], feature_names=feature_names, show=False)
    plt.title("SVM SHAP Summary for Class Bumps")
    plt.show()

    shap_mean_svm = np.abs(shap_values_svm_fixed).mean(axis=(0, 1))
    plt.figure(figsize=(8, 5))
    plt.barh(feature_names, shap_mean_svm)
    plt.xlabel("Mean SHAP Value")
    plt.title("SVM Global Feature Importance Across Classes")
    plt.show()


def run_lime(best_lr, best_svm, best_rf, best_gb, X_test, X_test_scaled, y_test):
    feature_names = [
        'X_Minimum', 'Y_Minimum', 'Minimum_of_Luminosity', 'Maximum_of_Luminosity',
        'Length_of_Conveyer', 'TypeOfSteel_A300', 'Steel_Plate_Thickness', 'Edges_Index',
        'Empty_Index', 'Square_Index', 'Outside_X_Index', 'Edges_X_Index', 'Edges_Y_Index',
        'Outside_Global_Index', 'Orientation_Index', 'Luminosity_Index', 'SigmoidOfAreas'
    ]

    class_names = ['Bumps', 'Dirtiness', 'K_Scatch', 'Other_Faults', 'Pastry', 'Stains', 'Z_Scratch']

    #Creating two explainers, an unscaled version for RF and GB and a scaled version for LR and SVM
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_test.values,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )

    lime_explainer_scaled = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_test_scaled,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )

    #The instance we wanna explain
    idx = 1
    print(f"Actual class: {y_test.iloc[idx]}")

    #Random Forest
    lime_exp_rf = lime_explainer.explain_instance(X_test.values[idx], best_rf.predict_proba, num_features=10, top_labels=1)
    lime_exp_rf.as_pyplot_figure(label=lime_exp_rf.top_labels[0])
    plt.title(f"RF LIME: Predicted: {class_names[lime_exp_rf.top_labels[0]]}/ Actual: {y_test.iloc[idx]}")
    plt.show()

    #Gradient Boosting
    lime_exp_gb = lime_explainer.explain_instance(X_test.values[idx], best_gb.predict_proba, num_features=10, top_labels=1)
    lime_exp_gb.as_pyplot_figure(label=lime_exp_gb.top_labels[0])
    plt.title(f"GB LIME: Predicted: {class_names[lime_exp_gb.top_labels[0]]}/ Actual: {y_test.iloc[idx]}")
    plt.show()

    #Logistic Regression
    lime_exp_lr = lime_explainer_scaled.explain_instance(X_test_scaled[idx], best_lr.predict_proba, num_features=10, top_labels=1)
    lime_exp_lr.as_pyplot_figure(label=lime_exp_lr.top_labels[0])
    plt.title(f"LR LIME: Predicted: {class_names[lime_exp_lr.top_labels[0]]}/ Actual: {y_test.iloc[idx]}")
    plt.show()

    #SVM
    lime_exp_svm = lime_explainer_scaled.explain_instance(X_test_scaled[idx], best_svm.predict_proba, num_features=10, top_labels=1)
    lime_exp_svm.as_pyplot_figure(label=lime_exp_svm.top_labels[0])
    plt.title(f"SVM LIME: Predicted: {class_names[lime_exp_svm.top_labels[0]]}/ Actual: {y_test.iloc[idx]}")
    plt.show()


def run_evaluation():
    (
        df, features, X, y,
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler, X_train_scaled, X_val_scaled, X_test_scaled
    ) = run_preprocessing()

    joblib.dump(scaler, '../models/scaler.pkl') 

    lr_grid, svm_grid, rf_grid, gb_grid = train_all_models(
        X_train, X_val, y_train, y_val, X_train_scaled, X_val_scaled
    )

    best_lr, best_svm, best_rf, best_gb = get_best_models(lr_grid, svm_grid, rf_grid, gb_grid)

    models, results_df = evaluate_models(best_lr, best_svm, best_rf, best_gb, X_test, X_test_scaled, y_test)

    plot_roc_curves(models, y_test)

    plot_confusion_matrices(models, y_test)

    run_shap(best_lr, best_svm, best_rf, best_gb, X_test, X_test_scaled)

    run_lime(best_lr, best_svm, best_rf, best_gb, X_test, X_test_scaled, y_test)


if __name__ == "__main__":
    run_evaluation()
