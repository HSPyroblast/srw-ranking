import csv
from pathlib import Path
import Levenshtein
import pandas as pd
import numpy as np
from data_processing import Analysis
from sklearn.metrics import accuracy_score
from data_processing.Jigsaw import output_wtl, output, output_metric
from sacrebleu import CHRF
import jiwer

# -------------------------------------------------------------------------
# Declare global storages
# -------------------------------------------------------------------------  
model_names = ['crest',
               'crowd',
                #'expert', 
               'gbda',
               'liama_1', 
               'liama_02', 
                #'liama_06', 
               'mice'
               ]

# ------------------------------------------------------------------------
# Functions to read data
# ------------------------------------------------------------------------
def read_data(file_path):
    df = pd.read_csv(file_path)
    return df

def get_value(df, id, field):
    res  = df.loc[df['Unnamed: 0'] == id, field].to_numpy()
    if len(res) == 0:
        return None
    if(len(res) > 1):
        print("?")
    return res[0]
    
# ------------------------------------------------------------------------
# Functions for obtaining performance measures
# ------------------------------------------------------------------------
def calculate_matching(answer, model, test):
    return int(answer.iloc[test]['gen_text2'] == get_value(model, test, 'gen_text'))

def calculate_edit_distance(answer, model, test):
    golden = answer.iloc[test]['gen_text2']
    if(not golden is None):
        golden = golden.split('\n')[0]
    model_res = get_value(model, test, 'gen_text')
    if(not model_res is None):
        model_res = model_res.split('\n')[0]

    return len(golden) if model_res is None else Levenshtein.distance(model_res, golden)

def calculate_mean_grades(answer, model, test):
    fields = ['grammar_score_gpt_0.2',
              'cohesiveness_score_gpt_0.2',
              'likableness_score_gpt_0.2',
              'fluency_score_gpt_0.2',
              'grammar_score_gpt_1.0',
              'cohesiveness_score_gpt_1.0',
              'likableness_score_gpt_1.0',
              'fluency_score_gpt_1.0',
              'grammar_score_mistral_0.2',
              'cohesiveness_score_mistral_0.2',
              'likableness_score_mistral_0.2',
              'fluency_score_mistral_0.2',
              'grammar_score_mistral_1.0',
              'cohesiveness_score_mistral_1.0',
              'likableness_score_mistral_1.0',
              'fluency_score_mistral_1.0'
              ]
    r = 0
    for field in fields:
        r += get_value(model, test, field) if get_value(model, test, field) is not None else 0
    return r

def calculate_chrf(answer, model, test):
    golden = answer.iloc[test]['gen_text2']
    if(not golden is None):
        golden = golden.split('\n')[0]
    model_res = get_value(model, test, 'gen_text')
    if(not model_res is None):
        model_res = model_res.split('\n')[0]
    else:
        model_res = '.'
    chrf = CHRF()

    return chrf.corpus_score([model_res], [[golden]]).score

def calculate_wer(answer, model, test):
    golden = answer.iloc[test]['gen_text2']
    if(not golden is None):
        golden = golden.split('\n')[0]
    model_res = get_value(model, test, 'gen_text')
    if(not model_res is None):
        model_res = model_res.split('\n')[0]
    else:
        model_res = '.'

    return jiwer.wer(golden, model_res)

def get_accuracy(answer, model_output, eval_fuction=calculate_edit_distance):
    a = [[0] * len(answer) for _ in model_output]
    for model in range(len(model_output)):
        for test in range(len(answer)):
            output = model_output[model]
            a[model][test] = eval_fuction(answer, output, test)
    return a

# ------------------------------------------------------------------------
# Function to compare results of 2 models
# ------------------------------------------------------------------------
delta = 0.01

def match(answer, first_model, second_model, test):
    r1 = calculate_matching(answer, first_model, test)
    r2 = calculate_matching(answer, second_model, test)
    return int(r1 > r2) - int(r1 < r2)

def edit_distance(answer, first_model, second_model, test):
    r1 = calculate_edit_distance(answer, first_model, test)
    r2 = calculate_edit_distance(answer, second_model, test)
    if(abs(r1 - r2) < delta*100):
        return 0
    if(r1 < r2):
        return 1
    else:
        return -1
    return int(r1 < r2) - int(r1 > r2)

def mean_grades(answer, first_model, second_model, test):    
    r1 = calculate_mean_grades(answer, first_model, test)
    r2 = calculate_mean_grades(answer, second_model, test)
    if(abs(r1 - r2) < delta):
        return 0
    if(r1 > r2):
        return 1
    else:
        return -1
    return int(r1 > r2) - int(r1 < r2)

def chrf(answer, first_model, second_model, test):
    r1 = calculate_chrf(answer, first_model, test)
    r2 = calculate_chrf(answer, second_model, test)
    if(abs(r1 - r2) < delta*100):
        return 0
    if(r1 > r2):
        return 1
    else:
        return -1
    return int(r1 > r2) - int(r1 < r2)

def wer(answer, first_model, second_model, test):
    r1 = calculate_chrf(answer, first_model, test)
    r2 = calculate_chrf(answer, second_model, test)
    if(abs(r1 - r2) < delta):
        return 0
    if(r1 > r2):
        return 1
    else:
        return -1
    return int(r1 < r2) - int(r1 > r2)

# ----------------------------------------------------------------
# Fill in the Win-Tie-Lose tables     
# ----------------------------------------------------------------    
def fill_wtl(answer, model_output, eval_fuction=edit_distance):
    n = len(model_output)
    wtl = [[[0 for k in range(3)] for j in range(n)] for i in range(n)]
    for first_model in range(n):
        for second_model in range(first_model+1, n):
            print(first_model, second_model)
            for test in range(len(answer)):
                first_model_output = model_output[first_model]
                second_model_output = model_output[second_model]
                r = eval_fuction(answer, first_model_output, second_model_output, test)
                wtl[first_model][second_model][-r+1] += 1
    return wtl

# ----------------------------------------------------------------
# Main computations
# ----------------------------------------------------------------
def measure_results(answer, model_output):
    for metric, name, score, compare in [
        ('Acc_matching', 'matching', calculate_matching, match),
        ('Acc_edit_distance', 'edit_distance', calculate_edit_distance, edit_distance),
        ('Acc_mean_grades', 'mean_grades', calculate_mean_grades, mean_grades),
        ('chrF', 'chrF', calculate_chrf, chrf),
        ('wer', 'wer', calculate_wer, wer),
    ]:
        yield metric, name, get_accuracy(answer, model_output, score), fill_wtl(answer, model_output, compare)


def evaluate_metrics(answer, model_output, model_names, folder, correlation_metric):
    scores = pd.DataFrame(index=model_names)
    columns = {'edit_distance': 'ED', 'wer': 'WER', 'chrF': 'chrF'}
    ratings = {}
    for metric, name, values, counts in measure_results(answer, model_output):
        output_metric(folder, model_names, metric, values)
        wtl_file = folder / f'WTL_{name}.csv'
        output_wtl(counts, model_names, wtl_file)
        if name in columns:
            scores[columns[name]] = np.mean(values, axis=1)
            ratings[name] = Analysis.rankings(model_names, wtl_file, folder, '_' + name)['bradley_terry']
        elif name == 'mean_grades':
            wtl = np.asarray(counts)
            left, right = np.triu_indices(len(model_names), 1)
            missing = np.isnan(values)
            ties = (missing[left] | missing[right]).sum(axis=1)
            wtl[left, right, 1] += ties
            wtl[left, right, 2] -= ties
            Analysis.rankings_from_counts(model_names, wtl.tolist(), folder, '_mean_grades')

    bt_file = folder / f'Ranking_Bradley_Terry_Evalica_{correlation_metric}.csv'
    Analysis.spearman_correlation(
        [folder / 'Results_Acc_edit_distance.csv', bt_file, folder / 'Results_wer.csv', folder / 'Results_chrF.csv'],
        ['Edit_distance', 'Bradley Terry', 'Word error rate', 'chrF'], folder / 'Spearman_Correlation.csv')
    return scores[['ED', 'WER', 'chrF']], ratings

def read_inputs(dataset):
    answer = read_data(dataset / 'results.csv')
    models = [read_data(dataset / 'models' / f'{name}.csv') for name in model_names]
    return answer, models

def evaluate(answer, models, folder):
    scores, ratings = evaluate_metrics(answer, models, model_names, folder, 'edit_distance')
    correlations = scores.assign(BT=ratings['edit_distance']).corr('spearman')
    return scores.assign(BT=ratings['chrF']), correlations


if __name__ == '__main__':
    answer, model_output = read_inputs(Path('datasets/CEval'))
    folder = Path('data/CEval')
    for metric, name, values, wtl in measure_results(answer, model_output):
        output(values, model_names, folder / f'Results_{metric}.csv')
        output_wtl(wtl, model_names, folder / f'WTL_{name}.csv')
