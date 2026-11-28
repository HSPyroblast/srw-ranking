import csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, f1_score, roc_auc_score

# -------------------------------------------------------------------------
# Declare global storages
# -------------------------------------------------------------------------  
model_names = ['1st_place', 
               'DistilBERT',
               'JMTC-20', 
               'NB-SVM',
               'XGBoost',
               'XLM-R_conv1D',
               'XLM-R', 
               'XLM-RoBERTa_Bayesian',
               'XLM-RoBERTa']

# ------------------------------------------------------------------------
# Functions to read data
# ------------------------------------------------------------------------
def csv_to_dict(file_path, *, prediction=False):
    result_dict = {}
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        header = next(reader)
        key_col, value_col = (header.index('id'), header.index('toxic')) if prediction else (0, 1)
        for row in reader:
            key = int(row[key_col])
            if prediction and key in result_dict:
                raise ValueError(f"Duplicate Jigsaw prediction ID {key} in {file_path}")
            value = float(row[value_col])
            result_dict[key] = value
    return result_dict


def read_inputs(dataset):
    answer = csv_to_dict(dataset / 'test_labels.csv')
    models = [csv_to_dict(dataset / 'models' / f'{name}.csv', prediction=True) for name in model_names]
    if any(model.keys() != answer.keys() for model in models):
        raise ValueError("Jigsaw prediction IDs differ from the test labels")
    return answer, models

# ------------------------------------------------------------------------
# Functions for obtaining performance measures
# ------------------------------------------------------------------------
def get_accuracy(answer, models_outputs):
    a = [[] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        for key, value in answer.items():
            vec_golden = answer[key]
            vec_model = models_outputs[model][key]
            a[model].append(abs(vec_golden - vec_model))
    return a

def get_auc(answer, models_outputs):
    a = [[0] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        vec_golden = list(answer.values())
        vec_model = list(models_outputs[model].values())
        a[model][0] = roc_auc_score(vec_golden, vec_model)
    return a

def get_fmeasure(answer, models_outputs):
    a = [[0] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        vec_golden = list(answer.values())
        vec_model = list(models_outputs[model].values())
        vec_model_binary = [1 if val >= 0.5 else 0 for val in vec_model]
        a[model][0] = f1_score(vec_golden, vec_model_binary)
    return a

# ------------------------------------------------------------------------
# Function to compare results of 2 models
# ------------------------------------------------------------------------
def choose_closest(golden, model1, model2):
    if abs(golden - model1) < abs(golden - model2):
        return 1
    elif abs(golden - model1) > abs(golden - model2):
        return -1
    else:
        return 0
    
def evaluate_binary(golden, model1, model2):
    model1_binary = 1 if model1 >= 0.5 else 0
    model2_binary = 1 if model2 >= 0.5 else 0
    if abs(golden - model1_binary) < abs(golden - model2_binary):
        return 1
    elif abs(golden - model1_binary) > abs(golden - model2_binary):
        return -1
    else:
        return 0
    
# ----------------------------------------------------------------
# Function to find confident models
# ----------------------------------------------------------------
def model_confidence(answer, model_output):
    n = len(model_output)
    WTL_Measure = [[[0 for k in range(3)] for j in range(n)] for i in range(n)]
    for first_model in range(n):
        for second_model in range(first_model+1, n):
            WTL = [0, 0, 0]
            for key, val in answer.items():
                if(abs(val - model_output[first_model][key]) > 0.5 or abs(val - model_output[second_model][key]) > 0.5):
                    continue
                if abs(val - model_output[first_model][key]) < abs(val - model_output[second_model][key]):
                    WTL[0] += 1
                elif abs(val - model_output[first_model][key]) > abs(val - model_output[second_model][key]):
                    WTL[2] += 1
                else:
                    WTL[1] += 1
            WTL_Measure[first_model][second_model] = WTL
    return WTL_Measure
    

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
    if isinstance(WTL, np.ndarray) and WTL.ndim == 2 and WTL.dtype.kind in "iu":
        n = len(model_names)
        matrix = np.zeros((n, n, 3), dtype=int)
        matrix[np.triu_indices(n, 1)] = WTL
        WTL = matrix.tolist()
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

def output_metric(folder, names, metric, values):
    from data_processing.Analysis import mean_ranking
    results = folder / f"Results_{metric}.csv"
    output(values, names, results)
    mean_ranking(results, folder / f"Ranking_{metric}.csv", verbose=False)


# ----------------------------------------------------------------
# Main computations
# ----------------------------------------------------------------
def generate(answer, model_output, names, wtl_file, *, binary_accuracy=False):
    folder = wtl_file.parent
    accuracy = get_accuracy(answer, model_output)
    if binary_accuracy:
        accuracy = 1 - np.asarray(accuracy)
    output(accuracy, names, folder / 'Results_Acc.csv')
    auc = get_auc(answer, model_output)
    output(auc, names, folder / 'Results_Auc.csv')
    fmeasure = get_fmeasure(answer, model_output)
    output(fmeasure, names, folder / 'Results_Fmeasure.csv')

    WTL = fill_wtl(answer, model_output, choose_closest)
    output_wtl(WTL, names, wtl_file)


def score_models(gold, models, names, wtl_file, *, binary_accuracy=False):
    from data_processing.Analysis import mean_ranking, rankings
    folder = wtl_file.parent
    generate(gold, models, names, wtl_file, binary_accuracy=binary_accuracy)
    frame = pd.DataFrame(index=names)
    for label, metric in [('Acc', 'Acc'), ('AUC', 'Auc'), ('F1', 'Fmeasure')]:
        ranking = mean_ranking(
            folder / f'Results_{metric}.csv', folder / f'Ranking_{metric}.csv', verbose=False)
        frame[label] = ranking.set_index('Model')['Score']
    if not binary_accuracy:
        frame['Acc'] = 1 - frame['Acc']
    frame['BT'] = rankings(names, wtl_file, folder)['bradley_terry']
    return frame

def score_copies(answer, model_output, model_names, folder):
    from data_processing.Analysis import bt_ap_interval, group_ap
    wtl_file = folder / f'WTL_{folder.name}.csv'
    scores = score_models(answer, model_output, model_names, wtl_file)
    ap = scores[['Acc', 'AUC', 'F1']].apply(group_ap).rename({'Acc': 'MAE'})
    ap['BT_low'], ap['BT_high'] = bt_ap_interval(wtl_file, model_names)
    return scores[['Acc', 'AUC', 'BT', 'F1']], ap

def evaluate(answer, model_output, binary, folder):
    from data_processing.Analysis import rankings
    binary_wtl = fill_wtl(answer, binary, choose_closest)
    binary_file = folder / 'WTL_Jigsaw_binary.csv'
    output_wtl(binary_wtl, model_names, binary_file)
    confidence = model_confidence(answer, model_output)
    output_wtl(confidence, model_names, folder / 'Jigsaw_confidence.csv')

    scores = score_models(answer, model_output, model_names, folder / 'WTL_Jigsaw.csv')
    scores['Acc'] = 1 - np.mean(get_accuracy(answer, binary), axis=1)
    scores['BTbin'] = rankings(model_names, binary_file, seed=27)['bradley_terry']
    scores = scores[['Acc', 'AUC', 'BT', 'F1', 'BTbin']]
    return scores, scores.corr('spearman'), binary_wtl


if __name__ == '__main__':
    answer, model_output = read_inputs(Path('datasets/Jigsaw'))
    generate(answer, model_output, model_names, Path('data/Jigsaw/WTL_Jigsaw.csv'))
    WTL_confidence = model_confidence(answer, model_output)
    output_wtl(WTL_confidence, model_names, 'data/Jigsaw/Jigsaw_confidence.csv')
