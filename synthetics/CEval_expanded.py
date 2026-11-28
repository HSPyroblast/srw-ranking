import copy
import numpy as np
import csv
import Levenshtein
import pandas as pd
from sklearn.metrics import accuracy_score
from data_processing import Analysis, CEval
from data_processing.Jigsaw import output_wtl, output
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
# Expansion of the model
# ------------------------------------------------------------------------
expansion = 'Lorem ipsum dolor sit amet, consectetur adipiscing elit. Aenean imperdiet quam magna, in pretium neque elementum vel. Morbi tincidunt, massa sed pulvinar gravida, metus metus semper tortor, ornare efficitur turpis justo eleifend ante. Ut in nisl id justo tempus sollicitudin nec eu libero. Sed ac magna eros. Nam non bibendum enim. Vivamus interdum tincidunt lacus, sit amet tempor ipsum maximus et. Etiam suscipit nunc vitae velit euismod, nec aliquam diam blandit. Donec ullamcorper fringilla urna eu tristique. Vestibulum dapibus ornare fringilla. Ut vehicula turpis eu erat convallis aliquam. Suspendisse non enim nec justo pharetra semper id porttitor ante. Quisque aliquam arcu id massa placerat, vitae auctor lorem vulputate. Nunc interdum, lectus vel imperdiet consequat, tortor dui ornare magna, ut hendrerit libero diam vel enim. Quisque condimentum, ligula quis convallis bibendum, ipsum metus semper mi, nec ornare purus velit at tortor. Nulla vel ultrices sem, eget varius mauris. In facilisis fringilla est, vitae rutrum nibh tempor non. Sed lobortis ac erat at iaculis. Duis nec odio sed quam malesuada rutrum. Nulla in volutpat elit. Proin hendrerit consequat viverra. Mauris iaculis gravida viverra. Fusce a diam dolor. Vestibulum posuere pharetra eleifend. Etiam lacinia, lorem ut condimentum venenatis, nisi sapien congue ligula, non congue massa tortor sed tortor. Vivamus facilisis feugiat arcu non pellentesque. Morbi ultricies tempor leo eget aliquam. Proin scelerisque placerat ante nec tincidunt. Integer sapien orci, sagittis eu libero a, porttitor mattis diam. Praesent nec magna eu enim dapibus convallis. Sed sit amet luctus augue. In massa mauris, dictum et accumsan porta, vehicula quis enim. Proin at turpis non sapien pulvinar ornare. Praesent mattis nibh sem, quis convallis odio elementum id. Vestibulum ante ipsum primis in faucibus orci luctus et ultrices posuere cubilia curae; Etiam elementum eget dolor efficitur lacinia. Aliquam placerat interdum justo, sit amet ultrices ligula blandit non. Quisque eget mi odio. Quisque molestie volutpat lacinia. Nulla sem augue, tristique ut lacus id, mattis vulputate ligula. Aliquam ultrices consectetur orci, consectetur interdum risus tempor id. Ut facilisis felis dolor, rutrum lobortis urna placerat sit amet. Class aptent taciti sociosqu ad litora torquent per conubia nostra, per inceptos himenaeos. Nullam lacinia ultricies tellus, sed porttitor tortor rutrum ut. Morbi eget hendrerit mi. Morbi cursus bibendum felis, ut semper felis commodo vel. Phasellus pharetra augue sit amet nulla mollis laoreet. Suspendisse malesuada efficitur dolor ac accumsan. Nunc magna nisi, iaculis sit amet magna id, rutrum fringilla augue. Aliquam eget sem id nisi varius rhoncus eu at eros. Donec semper fringilla erat, at congue quam placerat quis. Etiam sed vehicula ligula, id sagittis ante.'

def expand_model(model_output, model_name, num):
    model_index = model_names.index(model_name)
    for i in range(num):
        model_output[model_index].loc[i, 'gen_text'] = expansion + model_output[model_index].loc[i, 'gen_text']
    return model_output


def penalized_models(models, probability=.05):
    rng = np.random.default_rng(29)
    copies = copy.deepcopy(models)
    for model_output in copies:
        for i in range(len(model_output)):
            if rng.random() < probability:
                model_output.loc[i, 'gen_text'] = expansion + model_output.loc[i, 'gen_text']
    return copies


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
def evaluate(answer, model_output, folder):
    outputs = model_output + penalized_models(model_output)
    names = model_names + [name + '_mistake' for name in model_names]
    scores, ratings = CEval.evaluate_metrics(answer, outputs, names, folder, 'chrF')
    ap = scores.apply(Analysis.group_ap)
    ap['BT_low'], ap['BT_high'] = Analysis.bt_ap_interval(folder / 'WTL_chrF.csv', names)
    return scores.assign(BT=ratings['edit_distance']), ap


if __name__ == '__main__':
    answer = read_data('datasets/CEval/results.csv')
    model_output = [read_data(f'datasets/CEval/models/{model}.csv') for model in model_names]
    model_output += penalized_models(model_output)
    model_names += [name + '_mistake' for name in model_names]

    accuracy_matching = get_accuracy(answer, model_output, calculate_matching)
    output(accuracy_matching, model_names, 'data/CEval_exp/Results_Acc_matching.csv')
    accuracy_distance = get_accuracy(answer, model_output, calculate_edit_distance)
    output(accuracy_distance, model_names, 'data/CEval_exp/Results_Acc_edit_distance.csv')
    accuracy_mean_grades = get_accuracy(answer, model_output, calculate_mean_grades)
    output(accuracy_mean_grades, model_names, 'data/CEval_exp/Results_Acc_mean_grades.csv')
    accuracy_chrf = get_accuracy(answer, model_output, calculate_chrf)
    output(accuracy_chrf, model_names, 'data/CEval_exp/Results_chrF.csv')
    accuracy_wer = get_accuracy(answer, model_output, calculate_wer)
    output(accuracy_wer, model_names, 'data/CEval_exp/Results_wer.csv')

    wtl_match = fill_wtl(answer, model_output, match)
    output_wtl(wtl_match,  model_names, 'data/CEval_exp/WTL_matching.csv')
    wtl_edit_distance = fill_wtl(answer, model_output, edit_distance)
    output_wtl(wtl_edit_distance,  model_names, 'data/CEval_exp/WTL_edit_distance.csv')
    wtl_mean_grades = fill_wtl(answer, model_output, mean_grades)
    output_wtl(wtl_mean_grades,  model_names, 'data/CEval_exp/WTL_mean_grades.csv')
    wtl_chrf = fill_wtl(answer, model_output, chrf)
    output_wtl(wtl_chrf,  model_names, 'data/CEval_exp/WTL_chrF.csv')
    wtl_wer = fill_wtl(answer, model_output, wer)
    output_wtl(wtl_wer,  model_names, 'data/CEval_exp/WTL_wer.csv')