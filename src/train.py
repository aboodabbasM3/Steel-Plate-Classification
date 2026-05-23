#Importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, classification_report, roc_curve, auc
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

from preprocess import run_preprocessing


def train_logistic_regression(X_train_scaled, y_train, X_val_scaled, y_val):
    #First I will train a logistic regression model as the baseline and tune its hyperparameters using a GridSearchCV
    lr = LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear")

    param_grid = {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"]
    }

    lr_grid = GridSearchCV(estimator=lr, param_grid=param_grid, cv=5, scoring="f1_macro", return_train_score=True, n_jobs=-1)

    lr_grid.fit(X_train_scaled, y_train)

    print("The best Logistic Regression hyperparameters are:", lr_grid.best_params_)

    y_val_pred = lr_grid.predict(X_val_scaled)

    print(classification_report(y_val, y_val_pred))

    results = pd.DataFrame(lr_grid.cv_results_)
    results = results[[
        "param_C",
        "param_penalty",
        "mean_train_score",
        "mean_test_score"
    ]].sort_values(by="mean_test_score", ascending=False)
    results["generalization_gap"] = results["mean_train_score"] - results["mean_test_score"]
    print(results.head(10).to_string())

    return lr_grid


def train_svm(X_train_scaled, y_train, X_val_scaled, y_val):
    #Now I will train an SVM model and tune its hyperparameters as well
    svm = SVC(probability=True, class_weight="balanced")

    param_grid = {
        'C': [0.1, 1, 10, 100],
        'kernel': ["linear", "rbf"],
        'gamma': ['scale', 'auto']
    }

    svm_grid = GridSearchCV(estimator=svm, param_grid=param_grid, cv=5, scoring="f1_macro", return_train_score=True, n_jobs=-1)

    svm_grid.fit(X_train_scaled, y_train)

    print("The best SVM hyperparameters are::", svm_grid.best_params_)

    y_val_pred = svm_grid.predict(X_val_scaled)

    print(classification_report(y_val, y_val_pred))

    results = pd.DataFrame(svm_grid.cv_results_)
    results = results[[
        "param_C",
        "param_kernel",
        "param_gamma",
        "mean_train_score",
        "mean_test_score",
    ]].sort_values(by='mean_test_score', ascending=False)
    results["generalization_gap"] = results["mean_train_score"] - results["mean_test_score"]
    print(results.head(10).to_string())

    return svm_grid


def train_random_forest(X_train, y_train, X_val, y_val):
    #Now I will train a Random Forest model and tune its hyperparameters as well
    rf = RandomForestClassifier(class_weight="balanced", bootstrap=True, random_state=42)

    param_grid = {
        "n_estimators": [100, 200, 300, 400, 500, 600],
        "max_depth": [5, 8, 10],
        "max_features": ["sqrt"],
        "criterion": ["gini", "entropy"]
    }

    rf_grid = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, scoring="f1_macro", return_train_score=True, n_jobs=-1)

    rf_grid.fit(X_train, y_train)

    print("The best Random Forest hyperparameters are:", rf_grid.best_params_)

    y_val_pred = rf_grid.predict(X_val)

    print(classification_report(y_val, y_val_pred))

    results = pd.DataFrame(rf_grid.cv_results_)
    results = results[[
        "param_n_estimators",
        "param_max_depth",
        "param_max_features",
        "param_criterion",
        "mean_train_score",
        "mean_test_score"
    ]].sort_values(by='mean_test_score', ascending=False)
    results["generalization_gap"] = results["mean_train_score"] - results["mean_test_score"]
    print(results.head(10).to_string())

    return rf_grid


def train_gradient_boosting(X_train, y_train, X_val, y_val):
    #Now I will do the same for Gradient Boost
    gb = GradientBoostingClassifier(random_state=42)

    param_grid = {
        "n_estimators": [100, 200, 300, 400, 500, 600],
        "learning_rate": [0.01, 0.02, 0.03],
        "max_depth": [1, 2],
        "max_features": ["sqrt"]
    }

    gb_grid = GridSearchCV(estimator=gb, param_grid=param_grid, cv=5, scoring="f1_macro", n_jobs=-1, return_train_score=True)

    gb_grid.fit(X_train, y_train)

    print("The best Gradient Boosting hyperparameters are:", gb_grid.best_params_)

    y_val_pred = gb_grid.predict(X_val)

    print(classification_report(y_val, y_val_pred))

    results = pd.DataFrame(gb_grid.cv_results_)
    results = results[[
        "param_n_estimators",
        "param_learning_rate",
        "param_max_depth",
        "param_max_features",
        "mean_train_score",
        "mean_test_score"
    ]].sort_values(by="mean_test_score", ascending=False)
    results["generalization_gap"] = results["mean_train_score"] - results["mean_test_score"]
    print(results.head(10).to_string())

    return gb_grid


def train_all_models(X_train, X_val, y_train, y_val, X_train_scaled, X_val_scaled):
    lr_grid = train_logistic_regression(X_train_scaled, y_train, X_val_scaled, y_val)
    svm_grid = train_svm(X_train_scaled, y_train, X_val_scaled, y_val)
    rf_grid = train_random_forest(X_train, y_train, X_val, y_val)
    gb_grid = train_gradient_boosting(X_train, y_train, X_val, y_val)
    return lr_grid, svm_grid, rf_grid, gb_grid


if __name__ == "__main__":
    (
        df, features, X, y,
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler, X_train_scaled, X_val_scaled, X_test_scaled
    ) = run_preprocessing()

    lr_grid, svm_grid, rf_grid, gb_grid = train_all_models(
        X_train, X_val, y_train, y_val, X_train_scaled, X_val_scaled
    )
