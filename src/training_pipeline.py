# =============
# == Imports ==
# =============

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import random
import json
import numpy as np
import pandas as pd
import joblib

import seaborn as sns
import matplotlib.pyplot as plt
import sys

import sklearn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import precision_recall_fscore_support as score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

import optuna # Optimisation d'hyperparamètres

import preprocessing

import visualization as viz
from IPython.display import SVG
from visualization import SensitivitySpecificityScores as SespScores


# ===================
# == Preprocessing ==
# ===================


# Train a model based on given input and expected output.
def split_train_test_x_y(p_x : pd.DataFrame, p_y : pd.DataFrame, p_test_proportion = 0.3) :
    x_train, x_test, y_train, y_test = train_test_split(
        p_x, 
        p_y, 
        test_size = p_test_proportion, 
        stratify = p_y, 
        random_state = 0
    )
    return x_train, x_test, y_train, y_test


# Apply all of the preprocessing to a dataframe in order to be ready for training
def preprocess(p_data_frame : pd.DataFrame, p_liste_preprocessor : list[preprocessing.DataPreprocessor], p_fit : bool = False) -> pd.DataFrame :
    data_frame : pd.DataFrame = p_data_frame
    for preprocessor in p_liste_preprocessor :
        if (p_fit) :
            preprocessor.fit(data_frame)
        data_frame = preprocessor.transform(data_frame)
    return data_frame


def preprocess_and_split(p_data_frame : pd.DataFrame, p_type_list : list, p_liste_preprocessor : list[preprocessing.DataPreprocessor], p_test_proportion = 0.3) :
    drop_list1 = ["science_related", "scientific_reference", "scientific_context", "scientific_claim"]
    drop_list2 = ["Unnamed: 0", "tweet_id"]

    y = p_data_frame[p_type_list]
    x = p_data_frame.drop(columns=drop_list1)
    if "scientific_claim_or_reference" in p_data_frame:
        x = x.drop(columns=["scientific_claim_or_reference"])
    train_data, test_data, y_train, y_test = split_train_test_x_y(x, y, p_test_proportion)
    
    x_train = preprocess(train_data, p_liste_preprocessor, True)
    x_test = preprocess(test_data, p_liste_preprocessor, False)

    # Technically this is a preprocessing step...
    x_train = x_train.drop(columns=drop_list2)
    x_test = x_test.drop(columns=drop_list2)

    train_data.reset_index(drop = True, inplace = True)
    test_data.reset_index(drop = True, inplace = True)
    x_train.reset_index(drop = True, inplace = True)
    x_test.reset_index(drop = True, inplace = True)
    y_train.reset_index(drop = True, inplace = True)
    y_test.reset_index(drop = True, inplace = True)

    return train_data, test_data, x_train, x_test, y_train, y_test


# ===========
# == Train ==
# ===========


def find_best_params(p_x_train, p_y_train, p_classifier, p_nb_iteration) :
    classifier = None

    def objective0(trial) :
        classifier = GaussianNB()
        score = cross_val_score(classifier, p_x_train, p_y_train, cv=5, scoring='accuracy').mean()
        return score
    
    def objective1(trial) :
        classifier = KNeighborsClassifier()
        score = cross_val_score(classifier, p_x_train, p_y_train, cv=5, scoring='accuracy').mean()
        return score
    
    def objective2(trial) :
        C = trial.suggest_float('C', 0.001, 10)
        gamma = trial.suggest_float('gamma', 0.001, 1)
        kernel = trial.suggest_categorical('kernel', ['linear', 'rbf'])
        classifier = SVC(C=C, gamma=gamma, kernel=kernel)
        score = cross_val_score(classifier, p_x_train, p_y_train, cv=5, scoring='accuracy').mean()
        return score
    
    def objective3(trial) :
        n_estimators = trial.suggest_int('n_estimators', 1, 10)
        max_features = trial.suggest_categorical('max_features', ['log2', 'sqrt'])
        criterion = trial.suggest_categorical('criterion', ['gini', 'entropy'])
        max_depth = trial.suggest_int('max_depth', 1, 10)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        classifier = RandomForestClassifier(n_estimators=n_estimators, max_features=max_features, criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf)
        score = cross_val_score(classifier, p_x_train, p_y_train, cv=5, scoring='accuracy').mean()
        return score

    study = optuna.create_study(direction='maximize')
    if (p_classifier == 0) :
        study.optimize(objective0, n_trials=p_nb_iteration)
    elif (p_classifier == 1) :
        study.optimize(objective1, n_trials=p_nb_iteration)
    elif (p_classifier == 2) :
        study.optimize(objective2, n_trials=p_nb_iteration)
    elif (p_classifier == 3) :
        study.optimize(objective3, n_trials=p_nb_iteration)
    else :
        raise Exception(f"find_best_params(...) : Failed to find best parameters. \n classifier_type {p_classifier} doesn't exist.")
    return study.best_params


def build_pipeline(p_x : pd.DataFrame, p_y : pd.DataFrame, p_classifier : int, p_best_params : dict) :
    final_clf = 0
    if (p_classifier == 0) :
        final_clf = GaussianNB()
    elif (p_classifier == 1) :
        final_clf = KNeighborsClassifier()
    elif (p_classifier == 2) :
        final_clf = SVC(C = p_best_params["C"], gamma = p_best_params["gamma"], kernel = p_best_params["kernel"])
    elif (p_classifier == 3) :
        final_clf = RandomForestClassifier(
        n_estimators = p_best_params["n_estimators"],
        max_features = p_best_params["max_features"],
        criterion = p_best_params["criterion"],
        max_depth = p_best_params["max_depth"],
        min_samples_split = p_best_params["min_samples_split"],
        min_samples_leaf = p_best_params["min_samples_leaf"])
    else :
        raise Exception(f"build_pipeline(...) : Failed to build pipeline. \n classifier_type {p_classifier} doesn't exist.")
    
    pipeline_final = Pipeline([("clf", final_clf)])
    pipeline_final.fit(p_x, p_y)
    return pipeline_final


def prediction(p_pipeline, p_x_test) :
    return p_pipeline.predict(p_x_test)


def train_and_test(p_x_train, p_y_train, p_x_test, p_classifier_type, p_nb_iteration) :
    best_params = find_best_params(p_x_train, p_y_train, p_classifier_type, p_nb_iteration)
    pipeline = build_pipeline(p_x_train, p_y_train, p_classifier_type, best_params)
    y_pred_train = prediction(pipeline, p_x_train)
    y_pred_test = prediction(pipeline, p_x_test)
    return y_pred_train, y_pred_test


# Returns a list of (prediction train, real train, prediction test, real test)
def compute_all(p_data_frame : pd.DataFrame, p_target_columns, p_preprocessor_sets, p_params2, p_test_proportion = 0.3) :
    y_test_pred = []
    for preprocessor_set in p_preprocessor_sets :
        _train_data, _test_data, x_train, x_test, y_train, y_test = preprocess_and_split(p_data_frame, p_target_columns, preprocessor_set, p_test_proportion)
        for p2 in p_params2 :
            y_pred_train, y_pred_test = train_and_test(x_train, y_train, x_test, p2[0], p2[1])
            y_test_pred.append((y_pred_trian, y_train, y_pred_test, y_test))
    return y_test_pred


# ======================
# == Global Constants ==
# ======================


CLASSIFIER_TYPE = {
    "gaussian": 0,
    "knn": 1,
    "vector_machine": 2,
    "random_forest": 3,
}


# =========================
# == Treatment functions ==
# =========================


def true_positives(p_pred, p_real):
    return np.logical_and(p_pred, p_real)


def false_positives(p_pred, p_real):
    return np.logical_and(p_pred, np.logical_not(p_real))


def true_negatives(p_pred, p_real):
    return np.logical_and(np.logical_not(p_pred), np.logical_not(p_real))


def false_negatives(p_pred, p_real):
    return np.logical_and(np.logical_not(p_pred), p_real)
