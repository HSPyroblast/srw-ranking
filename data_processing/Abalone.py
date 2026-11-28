import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
import csv

# -------------------------------------------------------------------------
# Declare the total global storage of performance measures 
# -------------------------------------------------------------------------  
Accuracy = [0 for y in range(0, 9)]
Fmeasure = [0 for y in range(0, 9)]
AUC = [0 for y in range(0, 9)]

Accuracy_sep = [[] for y in range(9)]

# ------------------------------------------------------------------------
# Function to apply Stacking (KMeans then KNN)
# ------------------------------------------------------------------------
def stacking(model, X, Y, folds, modelName):
    # Predict clusters with KMeans
    pred = model.fit_predict(X)

    # Append to the dataset
    X = np.c_[X, pred]

    # Init KNN
    knn = KNeighborsClassifier(n_neighbors=3)

    # Init arrays for performance measures
    acc_array = [0] * folds
    f1_array = [0] * folds
    auc_array = [0] * folds

    # 10 times K Fold
    for i in range(folds):
        kf = KFold(n_splits=folds, shuffle=True)
        acc = 0
        f1 = 0
        auc_ = 0
        for train_index, test_index in kf.split(X):
            # Get the train and test (X & Y)
            X_train, X_test = X[train_index], X[test_index]
            Y_train, Y_test = Y[train_index], Y[test_index]
            # Train the Model
            knn.fit(X_train, Y_train)
            # Predict
            prediction = knn.predict(X_test)
            # Get Accuracy    
            acc = acc + accuracy_score(Y_test, prediction)
            # Get AUC
            if all(item == 1 for item in Y_test) == True:
                auc_ = auc_ + 1
            elif all(item == 0 for item in Y_test) == True:
                auc_ = auc_ + 0
            else:
                auc_ = auc_ + roc_auc_score(Y_test, prediction)
            # Get F1
            f1 = f1 + f1_score(Y_test, prediction)

        # Store the performance measures (10 values for each)
        acc_array[i] = acc / folds
        f1_array[i] = f1 / folds
        auc_array[i] = auc_ / folds

    # Return the performance measures
    return acc_array, f1_array, auc_array

# ------------------------------------------------------------------------
# General function to apply models and return performance measures
# ------------------------------------------------------------------------
def apply_model(model, kf, X, Y, folds, modelName):
    i = 1
    acc = 0.0
    f1 = 0.0
    auc_ = 0.0
    # Loop Fold times
    for train_index, test_index in kf.split(X):
        # Get the train and test (X & Y)
        X_train, X_test = X[train_index], X[test_index]
        Y_train, Y_test = Y[train_index], Y[test_index]
        # Train the Model
        model.fit(X_train, Y_train)
        # Predict
        pred = model.predict(X_test)
        # Get Accuracy    
        acc = acc + accuracy_score(Y_test, pred)
        # Get AUC
        if all(item == 1 for item in Y_test) == True:
            auc_ = auc_ + 1
        elif all(item == 0 for item in Y_test) == True:
            auc_ = auc_ + 0
        else:
            auc_ = auc_ + roc_auc_score(Y_test, pred)
        # Get F1
        f1 = f1 + f1_score(Y_test, pred)
        i = i + 1
    return acc / folds, f1 / folds, auc_ / folds

# -------------------------------------------------------------------------
# Helper function To pass models and store results 
# ------------------------------------------------------------------------- 
def compute(model, X, Y, shape, folds, modelName, col):
    # Init arrays for performance measures
    acc_array = [0] * folds
    f1_array = [0] * folds
    auc_array = [0] * folds

    # Apply Stacking if passed
    if modelName == "Stacking":
        acc_array, f1_array, auc_array = stacking(model, X, Y, folds, modelName)

    else:
        for i in range(folds):
            kf = KFold(n_splits=folds, shuffle=True, random_state=27)
            # Apply the passed model
            acc_array[i], f1_array[i], auc_array[i] = apply_model(model, kf, X, Y, folds, modelName)

    # Store all the pefromance measures in the global storage
    #Accuracy[col] = np.round(np.array(acc_array), 4)
    #Fmeasure[col] = np.round(np.array(f1_array), 4)
    #AUC[col] = np.round(np.array(auc_array), 4)
    Accuracy[col] = np.array(acc_array)
    Fmeasure[col] = np.array(f1_array)
    AUC[col] = np.array(auc_array)

    #In this case, the database is randomly split into 10 tests and the average of each test is taken. 
    print("Mean Accuracy of", folds, "x", folds, "Cross Validation of", modelName, " : ", np.array(acc_array).mean())
    print("F-Measure of", folds, "x", folds, "Cross Validation of", modelName, ": ", np.array(f1_array).mean())
    print("AUC of", folds, "x", folds, "Cross Validation of", modelName, ": ", np.array(auc_array).mean(), "\n")

# ------------------------------------------------------------------------
# Function to apply Stacking for each test separately
# ------------------------------------------------------------------------
def stacking_sep(model, X, Y, folds, modelName):
    # Predict clusters with KMeans
    pred = model.fit_predict(X)

    # Append to the dataset
    X = np.c_[X, pred]

    # Init KNN
    knn = KNeighborsClassifier(n_neighbors=3)

    # Init arrays for performance measures
    acc = []

    # folds times K Fold
    for i in range(folds):
        kf = KFold(n_splits=folds, shuffle=True)
        for train_index, test_index in kf.split(X):
            # Get the train and test (X & Y)
            X_train, X_test = X[train_index], X[test_index]
            Y_train, Y_test = Y[train_index], Y[test_index]
            # Train the Model
            knn.fit(X_train, Y_train)
            # Predict
            prediction = knn.predict(X_test)
            # Get Accuracy     
            for i in range(len(Y_test)):
                if (Y_test[i] == prediction[i]):
                    acc.append(1)
                else:
                    acc.append(0)

    # Return the performance measures
    return acc

# ------------------------------------------------------------------------
# General function to apply models and return performance measures
# ------------------------------------------------------------------------
def apply_model_sep(model, kf, X, Y, folds, modelName):
    i = 1
    acc = []
    # Loop Fold times
    for train_index, test_index in kf.split(X):
        # Get the train and test (X & Y)
        X_train, X_test = X[train_index], X[test_index]
        Y_train, Y_test = Y[train_index], Y[test_index]
        # Train the Model
        model.fit(X_train, Y_train)
        # Predict
        pred = model.predict(X_test)
        # Get Accuracy   
        for i in range(len(Y_test)):
            if (Y_test[i] == pred[i]):
                acc.append(1)
            else:
                acc.append(0)
        i = i + 1
    return acc

# -------------------------------------------------------------------------
# Compute results for each test item separately
# ------------------------------------------------------------------------- 
def compute_separately(model, X, Y, shape, folds, modelName, col):
    # Init arrays for performance measures
    acc_array = []

    # Apply Stacking if passed
    if modelName == "Stacking":
        acc_array = stacking_sep(model, X, Y, folds, modelName)

    else:
        for i in range(folds):
            kf = KFold(n_splits=folds, shuffle=True, random_state=27)
            # Apply the passed model
            acc_array += apply_model_sep(model, kf, X, Y, folds, modelName)

    # Store all the pefromance measures in the global storage
    Accuracy_sep[col] = np.array(acc_array)

# -------------------------------------------------------------------------
# Setup according to the datasets
# -------------------------------------------------------------------------  
def data_set(dataset):
    d = {'M': 0, 'F': 1, "I": 2}
    dataset[0] = dataset[0].map(d)
    dataset[8] = np.where(dataset[8] >= 10, 0, 1)
    array = dataset.values
    X = array[:, 0:7]
    Y = array[:, 8]
    return X, Y, array.shape[0]

# -------------------------------------------------------------------------
# Models initialisation
# ------------------------------------------------------------------------- 
models = [BaggingClassifier(), RandomForestClassifier(), AdaBoostClassifier(algorithm='SAMME'),
          KNeighborsClassifier(n_neighbors=3), SVC(kernel='linear', C=1), SVC(kernel='rbf', C=1),
          GaussianNB(), DecisionTreeClassifier(), KMeans(n_clusters=5)]

model_names = ["Bagging with DT", "Random Forest", "AdaBoost", "3NN", "Linear SVM", "RBF SVM",
               "Naive Bayes", "Decision Tree", "Stacking"]

# ----------------------------------------------------------------
# Read the data sets
# ----------------------------------------------------------------
abalone = pd.read_csv('datasets/abalone/abalone.data', header=None)

dataset = abalone
dataset_name = 'Abalone'

folds = 10

# ----------------------------------------------------------------
# Fill in the Win-Tie-Lose tables     
# ----------------------------------------------------------------
def fill_wtl(WTL_Measure, MeasureArray):
    for first_model in range(9):
        for second_model in range(first_model + 1, 9):
            WTL = [0, 0, 0]
            for test in range(len(MeasureArray[0])):
                if MeasureArray[first_model][test] > MeasureArray[second_model][test]:
                    WTL[0] += 1
                elif MeasureArray[first_model][test] == MeasureArray[second_model][test]:
                    WTL[1] += 1
                else:
                    WTL[2] += 1
            WTL_Measure[first_model][second_model] = WTL
    return WTL_Measure

# ----------------------------------------------------------------
# Store the Win-Tie-Lose tables in csv
# ----------------------------------------------------------------
def store_wtl(WTL, model_names, writer):
    for row in range(len(WTL)):
        out = [model_names[row]]
        for col in range(len(WTL)):
            out.append(WTL[row][col])
        writer.writerow(out)

def output_wtl(WTL, model_names, file_name):
    fl = open(file_name, 'w', newline="\n", encoding="utf-8")
    writer = csv.writer(fl)
    m_str = [" "]
    for i in range(len(model_names)):
        m_str.append(model_names[i])

    writer.writerow(m_str)
    store_wtl(WTL, model_names, writer)

# ----------------------------------------------------------------
# Get results
# ----------------------------------------------------------------
def output(MeasureArray, model_names, file_name):
    fl = open(file_name, 'w', newline="\n", encoding="utf-8")
    writer = csv.writer(fl)
    m_str = []
    for i in range(len(model_names)):
        m_str.append(model_names[i])
    writer.writerow(m_str)

    for test in range(folds):
        str = []
        for model in range(len(model_names)):
            str.append(MeasureArray[model][test])
        writer.writerow(str)

# ----------------------------------------------------------------
# Main computation loop
# ----------------------------------------------------------------
if __name__ == '__main__':
    X, Y, shape = data_set(dataset)
    col = 0
    for model, name in zip(models, model_names):
        compute_separately(model, X, Y, shape, folds, name, col)
        compute(model, X, Y, shape, folds, name, col)
        col += 1

    WTL_acc_sep = [[[0 for k in range(3)] for j in range(9)] for i in range(9)]
    WTL_acc_sep = fill_wtl(WTL_acc_sep, Accuracy_sep)
    output_wtl(WTL_acc_sep, model_names, 'data/abalone/WTL_Acc_sep.csv')

    WTL_Acc = [[[0 for k in range(3)] for j in range(9)] for i in range(9)]
    WTL_Acc = fill_wtl(WTL_Acc, Accuracy)
    output(Accuracy, model_names, "data/abalone/Results_Acc.csv")
    output_wtl(WTL_Acc, model_names, 'data/abalone/WTL_Acc.csv')
    WTL_Auc = [[[0 for k in range(3)] for j in range(9)] for i in range(9)]
    WTL_Auc = fill_wtl(WTL_Auc, AUC)
    output(AUC, model_names, "data/abalone/Results_Auc.csv")
    output_wtl(WTL_Auc, model_names, 'data/abalone/WTL_Auc.csv')
    WTL_Fmeasure = [[[0 for k in range(3)] for j in range(9)] for i in range(9)]
    WTL_Fmeasure = fill_wtl(WTL_Fmeasure, Fmeasure)
    output(Fmeasure, model_names, "data/abalone/Results_Fmeasure.csv")
    output_wtl(WTL_Fmeasure, model_names, 'data/abalone/WTL_Fmeasure.csv')