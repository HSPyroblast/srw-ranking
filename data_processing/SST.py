import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_squared_error, f1_score, roc_auc_score

# -------------------------------------------------------------------------
# Declare global storages
# -------------------------------------------------------------------------  
model_names = ['fasttext', 
               'flair-bert',
               'flair-elmo', 
               'logistic',
               'svm',
               'textblob',
               'transformer', 
               'vader',
              ]   

# ------------------------------------------------------------------------
# Functions to read data
# ------------------------------------------------------------------------
def read_sst(filepath):
    label_dict = {}

    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            if line.startswith("__label__"):
                label_part, _ = line.split('\t', 1)
                label = int(label_part.replace("__label__", ""))
                label_dict[i] = label
    
    return label_dict

# ------------------------------------------------------------------------
# Functions for obtaining performance measures
# ------------------------------------------------------------------------
def get_accuracy(answer, models_outputs):
    a = [[] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        for key, value in answer.items():
            vec_golden = answer[key]
            vec_model = models_outputs[model][key]
            a[model].append(1 if vec_golden == vec_model else 0)
    return a

def get_fmeasure(answer, models_outputs):
    a = [[0] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        vec_golden = list(answer.values())
        vec_model = list(models_outputs[model].values())
        a[model][0] = f1_score(vec_golden, vec_model, average='weighted')
    return a

# ------------------------------------------------------------------------
# Function to compare results of 2 models
# ------------------------------------------------------------------------
def check_match(golden, model1, model2):
    if (golden == model1) and not (golden == model2):
        return 1
    elif not (golden == model1) and (golden == model2):
        return -1
    else:
        return 0 

# ----------------------------------------------------------------
# Fill in the Win-Tie-Lose tables     
# ----------------------------------------------------------------    
def fill_wtl(answer, model_output, func_evaluate, *args):
    n = len(model_output)
    WTL_Measure = [[[0 for k in range(3)] for j in range(n)] for i in range(n)]
    for first_model in range(n):
        for second_model in range(first_model+1, n):
            WTL = [0, 0, 0]
            for key, val in answer.items():
                if func_evaluate(val, model_output[first_model][key], model_output[second_model][key]) == 1:
                    WTL[0] += 1
                elif func_evaluate(val, model_output[first_model][key], model_output[second_model][key]) == 0:
                    WTL[1] += 1
                else:
                    WTL[2] += 1
            WTL_Measure[first_model][second_model] = WTL
    return WTL_Measure
    
# ----------------------------------------------------------------
# Store the Win-Tie-Lose Tables in csv
# ----------------------------------------------------------------
def store_wtl(WTL, model_names, writer):
    for row in range(len(WTL)):
        out = [model_names[row]]
        for col in range(len(model_names)):
            out.append(WTL[row][col])
        writer.writerow(out)

def output_wtl(WTL, model_names, file_name):
    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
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
    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    fl = open(file_name, 'w', newline="\n", encoding="utf-8")
    writer = csv.writer(fl)
    m_str = []
    for i in range(len(model_names)):
        m_str.append(model_names[i])
    writer.writerow(m_str)

    for test in range(len(MeasureArray[0])):
        st = []
        for model in range(len(model_names)):
            st.append(MeasureArray[model][test])
        writer.writerow(st)

# ----------------------------------------------------------------
# Main computations
# ----------------------------------------------------------------
if __name__ == '__main__':
    answer = read_sst('datasets/SST/sst_test.txt')
    model_output = [dict() for _ in range(len(model_names))]
    for i in range(len(model_names)):
        name = model_names[i]
        model_output[i] = read_sst('datasets/SST/models/' + name + '.txt')
    
    accuracy = get_accuracy(answer, model_output)
    output(accuracy, model_names, 'data/SST/Results_Acc.csv')
    fmeasure = get_fmeasure(answer, model_output)
    output(fmeasure, model_names, 'data/SST/Results_Fmeasure.csv')
    
    WTL = fill_wtl(answer, model_output, check_match)
    output_wtl(WTL, model_names, 'data/SST/WTL_SST.csv')