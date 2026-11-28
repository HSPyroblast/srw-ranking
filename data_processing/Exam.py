import csv
import numpy as np
from sklearn.metrics import mean_squared_error, f1_score, roc_auc_score

# -------------------------------------------------------------------------
# Declare global storages
# -------------------------------------------------------------------------  
model_names = ['BERT', 
               'llm-xgboost-abc',
               'MiniLM', 
               'Model_Hub',
               'Transformers',]

# ------------------------------------------------------------------------
# Functions to read data
# ------------------------------------------------------------------------
def read_labels(file_path):
    result_dict = {}
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            key = int(row[0])
            values = str(row[-1])
            result_dict[key] = values
    return result_dict

def csv_to_dict(file_path):
    result_dict = {}
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            key = int(row[0])
            value = row[1]
            result_dict[key] = value.split(' ')[:3]
    return result_dict

# ------------------------------------------------------------------------
# Functions for obtaining performance measures
# ------------------------------------------------------------------------
def get_accuracy(answer, models_outputs):
    a = [[] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        for key, value in answer.items():
            vec_golden = answer[key]
            vec_model = models_outputs[model][key]
            a[model].append(1 if vec_golden in vec_model else 0)
    return a

def get_map3(answer, models_outputs):
    a = [[] for _ in range(len(models_outputs))]
    for model_idx in range(len(models_outputs)):
        for key, value in answer.items():
            vec_golden = answer[key]
            vec_model = models_outputs[model_idx][key]
            if vec_golden == vec_model[0]:
                a[model_idx].append(1.0)
            elif len(vec_model) > 1 and vec_golden == vec_model[1]:
                a[model_idx].append(0.5)
            elif len(vec_model) > 2 and vec_golden == vec_model[2]:
                a[model_idx].append(0.33)
            else:
                a[model_idx].append(0.0)
    return a

# ------------------------------------------------------------------------
# Function to compare results of 2 models
# ------------------------------------------------------------------------
def evaluate_map3(golden, model1, model2):
    rank1 = model1.index(golden) if golden in model1 else 3
    rank2 = model2.index(golden) if golden in model2 else 3
    if rank1 < rank2:
        return 1
    elif rank1 > rank2:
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

    for test in range(len(MeasureArray[0])):
        st = []
        for model in range(len(model_names)):
            st.append(MeasureArray[model][test])
        writer.writerow(st)

# ----------------------------------------------------------------
# Main computations
# ----------------------------------------------------------------
if __name__ == '__main__':
    answer = read_labels('datasets/Science_exam/test_labels.csv')
    model_output = [dict() for _ in range(len(model_names))]
    for i in range(len(model_names)):
        name = model_names[i]
        model_output[i] = csv_to_dict('datasets/Science_exam/models/' + name + '.csv')
    
    accuracy = get_accuracy(answer, model_output)
    output(accuracy, model_names, 'data/Science_exam/Results_Acc.csv')
    map3 = get_map3(answer, model_output)
    output(map3, model_names, 'data/Science_exam/Results_Map3.csv')

    WTL = fill_wtl(answer, model_output, evaluate_map3)
    output_wtl(WTL, model_names, 'data/Science_exam/WTL_exam.csv')