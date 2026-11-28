import csv
import Levenshtein
import pandas as pd
import numpy as np
import jiwer
import math
import copy

from itertools import product
from pathlib import Path
from scipy import stats
from sklearn.metrics import accuracy_score
from data_processing.Jigsaw import output_wtl, output
from sacrebleu import CHRF
from evalica import bradley_terry, indexing, Winner

# -------------------------------------------------------------------------
# Declare global storages
# -------------------------------------------------------------------------  
model_names = ['crest',
               'crowd',
                #'expert', 
               'gbda',
                #'liama_1', 
                #'liama_02', 
                #'liama_06', 
               'mice'
               ]

# ------------------------------------------------------------------------
# Functions to generate draws
# ------------------------------------------------------------------------
rng = np.random.default_rng(seed=23)

def generate_draw(model_output, prob, rng=rng):
    for i in range(len(model_output[0])):
        if rng.random() < prob:
            for model in range(0, len(model_output)):
                model_output[model].loc[i, 'gen_text'] = model_output[0].iloc[i]['gen_text']
    return model_output
    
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
    a = [[0] * len(answer) for _ in range(len(model_names))]
    for model in range(len(model_names)):
        for test in range(len(answer)):
            output = model_output[model]
            a[model][test] = eval_fuction(answer, output, test)
    return a

# ------------------------------------------------------------------------
# Function to compare results of 2 models
# ------------------------------------------------------------------------
delta = 0.1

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
            #print(first_model, second_model)
            for test in range(len(answer)):
                first_model_output = model_output[first_model]
                second_model_output = model_output[second_model]
                r = eval_fuction(answer, first_model_output, second_model_output, test)
                wtl[first_model][second_model][-r+1] += 1
    return wtl

# ----------------------------------------------------------------
# Calculate ratings
# ----------------------------------------------------------------
redundancy_coefficient = 30

def WTL_to_pairs_with_ties(file, limit=-1, rng=rng):
    input_df = pd.read_csv(file)
    headers = input_df.columns.tolist()
    headers = [header for header in headers if header.strip()]
    input_df.index = headers

    if(limit == -1):
        n = len(headers)
        limit = int(n*math.log2(n)*redundancy_coefficient)
        limit = max(100, limit)

    df = pd.DataFrame(columns=['left', 'right', 'label'])
    for row, column in product(headers, repeat=2):
        if input_df.index.get_loc(row) < input_df.index.get_loc(column):
            wtl = [int(elem) for elem in input_df.loc[row, column][1:-1].split(",")]
            matches = wtl[0] + wtl[1] + wtl[2]
            if (matches < limit):
                for i in range(wtl[0]):
                    df.loc[len(df)] = [row, column, Winner.X]
                for i in range(wtl[2]):
                    df.loc[len(df)] = [row, column, Winner.Y]
            else:
                for i in range(limit):
                    random_number = rng.integers(low=1, high=matches+1)
                    if (random_number <= wtl[0]):
                        df.loc[len(df)] = [row, column, Winner.X]
                    elif (random_number > wtl[0] + wtl[1]):
                        df.loc[len(df)] = [row, column, Winner.Y]
                    else:
                        df.loc[len(df)] = [row, column, Winner.Draw]
    
    return df

def calculate_bradley_terry_evalica(file, rng=rng):
    df = WTL_to_pairs_with_ties(file, rng=rng)
    result = bradley_terry(df['left'], df['right'], df['label'], limit=100)
    result.scores.sort_values(ascending=False)
    return result.scores

def mean_ranking(file):
    df = pd.read_csv(file)
    df = df.mean()
    df = df.sort_values(ascending=False)
    df = df.to_frame().reset_index()
    df.columns = ['Model', 'Score']
    return df

def build_graph(x, y, file='data/CEval_draws/Probability_Graph.png'):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker='o', linestyle='-', color='b')
    plt.xlabel('Probability of draw')
    plt.ylabel('Correlation between BT and Mean ranking')
    plt.grid(False)
    plt.savefig(file)
    plt.close()

# ----------------------------------------------------------------
# Main computations
# ----------------------------------------------------------------
def draw_curve(dataset, folder, *, test=1000, step=0.01):
    answer = read_data(dataset / 'results.csv')
    model_output = [read_data(dataset / 'models' / f'{model}.csv') for model in model_names]
    scores_file = folder / 'Results_edit_distance.csv'
    wtl_file = folder / 'WTL_edit_distance.csv'
    rng = np.random.default_rng(seed=23)
    x = np.arange(0, 1, step)
    y = []
    for prob in x:
        print(prob)
        cor = 0
        for t in range(test):
            model_output_upd = copy.deepcopy(model_output)
            generate_draw(model_output_upd, prob, rng)
            accuracy_edit_distance = get_accuracy(answer, model_output_upd, calculate_edit_distance)
            output(accuracy_edit_distance, model_names, scores_file)
            wtl_edit_distance = fill_wtl(answer, model_output_upd, edit_distance)
            output_wtl(wtl_edit_distance,  model_names, wtl_file)
            rank1 = calculate_bradley_terry_evalica(wtl_file, rng).index.tolist()
            rank2 = mean_ranking(scores_file)['Model'].tolist()
            cor += stats.spearmanr(rank1, rank2[::-1]).correlation
        y.append(cor / test)
        print(cor / test)
    build_graph(x, y, folder / 'Probability_Graph.png')
    curve = pd.DataFrame({'draw_probability': x, 'correlation': y, 'trials': test})
    curve.to_csv(folder / 'edit_distance_trials.csv', index=False)
    return curve


if __name__ == '__main__':
    draw_curve(Path('datasets/CEval'), Path('data/CEval_draws'))
