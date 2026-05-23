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

import os

def load_data(csv_path=None):
    if csv_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(base_dir, '../data/raw/faults.csv')
    df = pd.read_csv(csv_path)
    return df


def inspect_data(df):
    print(df)
    df.info()
    print(df.columns)


def create_target(df):
    #The target columns are one hot encoded, and for classification we want them to be in the same column for predicting
    #So i am making a new column 'Target'
    df["Target"] = df[['Pastry','Z_Scratch','K_Scatch','Stains','Dirtiness','Bumps','Other_Faults']].idxmax(axis=1)

    #Now I can drop the original one hot encoded columns
    df = df.drop(columns=['Pastry', 'Z_Scratch', 'K_Scatch','Stains', 'Dirtiness', 'Bumps', 'Other_Faults'])

    print(df["Target"].value_counts())
    return df


def check_data_quality(df):
    #Checking for missing rows
    print(df.isna().sum())

    #Checking for duplicates
    print(df.duplicated().sum())

    #All features are numeric so no need for further encoding
    print(df.shape)


def plot_correlation_heatmap(df):
    corr = df.iloc[:, :27].corr()

    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, cmap='coolwarm', annot=True, fmt=".2f")
    plt.title("Features Correlation Heatmap")
    plt.show()


def select_features_vif(df):
    #By looking at the heatmap we have alot of highly correlated features, to further investigate these redudant features i will use VIF scores
    #which is a measure that detects the multicollinearity of a feature, which is how much a feature is influenced by other features
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    features = df.iloc[:, :27]

    vif_data = pd.DataFrame()
    vif_data["Feature"] = features.columns
    vif_data["VIF"] = [variance_inflation_factor(features.values, i) for i in range(features.shape[1])]
    vif_data = vif_data.sort_values(by="VIF", ascending=False)
    print(vif_data.to_string(index=False, float_format="{:,.2f}".format))

    #Usually we remove features with a VIF of over 10-15, so i am going to remove X_Max, Y_Max since they are the worst offenders then recompute
    features = features.drop(columns=["X_Maximum", "Y_Maximum"])

    vif_data = pd.DataFrame()
    vif_data["Feature"] = features.columns
    vif_data["VIF"] = [variance_inflation_factor(features.values, i) for i in range(features.shape[1])]
    vif_data = vif_data.sort_values(by="VIF", ascending=False)
    print(vif_data.to_string(index=False, float_format="{:,.2f}".format))

    #After looking at the results we will remove a few very high columns then calculate again
    features = features.drop(columns=["TypeOfSteel_A400", "LogOfAreas", "Log_X_Index", "Pixels_Areas", "Sum_of_Luminosity",
                                       "Log_Y_Index", "X_Perimeter", "Y_Perimeter"])

    vif_data = pd.DataFrame()
    vif_data["Feature"] = features.columns
    vif_data["VIF"] = [variance_inflation_factor(features.values, i) for i in range(features.shape[1])]
    vif_data = vif_data.sort_values(by="VIF", ascending=False)
    print(vif_data.to_string(index=False, float_format="{:,.2f}".format))

    #I kept reiterating and calculating and in the end I removed many columns and these are the features I removed
    removed_features = set(df.columns) - set(features.columns)
    print(removed_features)

    return features


def plot_class_distribution(df):
    #Trying to quantify the class imbalances
    print(df["Target"].value_counts(normalize=True) * 100)

    df["Target"].value_counts().plot(kind="pie", autopct="%1.1f%%")
    plt.title("Class Distribution")
    plt.show()


def define_features_and_target(df, features):
    #Defining Features and target
    X = df[features.columns]
    y = df["Target"]
    return X, y


def split_data(X, y):
    #Splitting the data into training, validation, and testing (70/15/15 split)

    #Initial 70/30 split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    #Second validation and test split
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    print(X_train.shape, X_val.shape, X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train, X_val, X_test):
    #Scaling X for my logistic regression and SVM models, I am doing this after the split so there is no data leakage
    scaler = StandardScaler()

    #fitting the scaler only on the training data (So there is no leakage)
    X_train_scaled = scaler.fit_transform(X_train)

    #transforming the val and test sets
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    #To handle this imbalance I will use the class_weight = balanced parameter in each of my ML models

    return scaler, X_train_scaled, X_val_scaled, X_test_scaled


def run_preprocessing(csv_path=None):
    df = load_data(csv_path)
    inspect_data(df)
    df = create_target(df)
    check_data_quality(df)
    plot_correlation_heatmap(df)
    features = select_features_vif(df)
    plot_class_distribution(df)
    X, y = define_features_and_target(df, features)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    scaler, X_train_scaled, X_val_scaled, X_test_scaled = scale_features(X_train, X_val, X_test)
    return (
        df, features, X, y,
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler, X_train_scaled, X_val_scaled, X_test_scaled
    )


if __name__ == "__main__":
    run_preprocessing()
