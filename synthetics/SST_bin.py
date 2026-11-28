import csv
from pathlib import Path
import numpy as np
import pandas as pd
from data_processing import Analysis, SST
from data_processing.Jigsaw import output_metric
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

def read_sst_model(filepath):
    model_dict = {}

    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t')
            if parts[0].startswith("__label__") and len(parts) >= 2:
                label = int(parts[0].replace("__label__", ""))
                score = abs(float(parts[1]))
                model_dict[i] = (label, score)
    
    return model_dict


# ------------------------------------------------------------------------
# Functions for obtaining performance measures
# ------------------------------------------------------------------------
def get_accuracy(answer, models_outputs):
    a = [[] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        for key, value in answer.items():
            vec_golden = answer[key]
            vec_model = models_outputs[model][key][0]
            score_model = models_outputs[model][key][1]
            a[model].append(score_model if vec_golden == vec_model else (1-score_model)/4)
    return a

def get_fmeasure(answer, models_outputs):
    a = [[0] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        vec_golden = list(answer.values())
        vec_model = [pair[0] for pair in models_outputs[model].values()]
        a[model][0] = f1_score(vec_golden, vec_model, average='weighted')
    return a

# ------------------------------------------------------------------------
# Function to compare results of 2 models
# ------------------------------------------------------------------------
def check_match(golden, model1, model2):
    if (golden == model1[0]) and not (golden == model2[0]):
        return 1
    elif not (golden == model1[0]) and (golden == model2[0]):
        return -1
    else:
        return 0 
    
delta = 0.01

def check_score(golden, model1, model2):
    if (golden == model1[0]) and not (golden == model2[0]):
        return 1
    elif not (golden == model1[0]) and (golden == model2[0]):
        return -1

    if(golden == model1[0]):
        if model1[1] > model2[1] + delta:
            return 1
        elif model1[1] < model2[1] - delta:
            return -1
        else:
            return 0
    else:
        if model2[1] > model1[1] + delta:
            return -1
        elif model2[1] < model1[1] - delta:
            return 1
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
def generate(answer, model_output, model_names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    model_to_binary = []
    for model in model_output:
        model_to_binary.append({key: (1, value[1]) for key, value in model.items()})
    model_names = model_names + [name + '_binary' for name in model_names]
    model_output = model_output + model_to_binary
    
    accuracy = get_accuracy(answer, model_output)
    output(accuracy, model_names, folder / 'Results_Acc.csv')
    fmeasure = get_fmeasure(answer, model_output)
    output(fmeasure, model_names, folder / 'Results_Fmeasure.csv')
    
    WTL = fill_wtl(answer, model_output, check_score)
    output_wtl(WTL, model_names, folder / 'WTL_SST.csv')
    for metric in ('Acc', 'Fmeasure'):
        Analysis.mean_ranking(folder / f'Results_{metric}.csv', folder / f'Ranking_{metric}.csv', verbose=False)
    return np.asarray(accuracy), np.ravel(fmeasure), np.asarray(WTL)


def read_inputs(dataset):
    answer = SST.read_sst(dataset / 'sst_test.txt')
    model_output = [read_sst_model(dataset / 'models' / f'{name}.txt') for name in model_names]
    return answer, model_output

def evaluate(answer, model_output, folder):
    all_accuracy, all_f1, wtl = generate(answer, model_output, model_names, folder)
    n = len(model_names)

    labels = [{i: label for i, (label, _) in model.items()} for model in model_output]
    hard_accuracy = SST.get_accuracy(answer, labels)
    output_metric(folder, model_names, 'Acc_ws', hard_accuracy)
    hard_counts = SST.fill_wtl(answer, labels, SST.check_match)
    wtl_file = folder / 'WTL_SST_ws.csv'
    output_wtl(hard_counts, model_names, wtl_file)
    hard_bt = Analysis.rankings(model_names, wtl_file, folder, '_ws')['agg_score']
    hard_scores = pd.DataFrame({'Acc': np.mean(hard_accuracy, axis=1), 'BT': hard_bt, 'F1': all_f1[:n]})

    soft_bt = Analysis.rankings_from_counts(model_names, wtl[:n, :n].tolist(), folder)
    scores = pd.DataFrame({'Acc': all_accuracy[:n].mean(axis=1), 'BT': soft_bt['bradley_terry'],
                           'F1': all_f1[:n]})
    corr = scores.assign(BT=soft_bt['agg_score'], BTbin=hard_bt).corr('spearman')
    columns = ['Acc', 'F1', 'BTbin', 'BT']
    correlations = corr.loc[columns, columns].copy()
    correlations.index = correlations.columns = ['Accuracy', 'Fmeasure', 'Bradley Terry', 'BT2']
    correlations.round(4).to_csv(folder / 'Spearman_Correlation.csv', index_label=' ')

    binary_names = model_names + [name + '_binary' for name in model_names]
    lo, hi = Analysis.bt_ap_interval(folder / 'WTL_SST.csv', binary_names)
    f1_ap = Analysis.group_ap(all_f1, copies_positive=True)
    print(f'SST F1 AP (originals positive): {Analysis.group_ap(all_f1)}')
    print(f'SST F1 AP (copies positive): {f1_ap}')
    ap = {'Acc': Analysis.group_ap(all_accuracy.mean(axis=1)), 'BT_low': lo, 'BT_high': hi, 'F1': f1_ap}
    return hard_scores, scores, corr, pd.Series(ap), hard_counts


if __name__ == '__main__':
    answer, model_output = read_inputs(Path('datasets/SST'))
    generate(answer, model_output, model_names, Path('data/SST'))
