import csv
import numpy as np
from sklearn.metrics import mean_squared_error, f1_score, roc_auc_score

# -------------------------------------------------------------------------
# Declare global storages
# -------------------------------------------------------------------------  
model_names = ['DistilBERT', 
               'LogisticRegression_ClassifierChain',
               'Naive_Bayes', 
               'TF-IDF_and_Multi_algorithm',
               'TF-IDF_NLTK',
               'Transformers',
               'Word2Vec']
parameters = []

# ------------------------------------------------------------------------
# Functions to read data and delete tests with unknown answer
# ------------------------------------------------------------------------
def csv_to_dict(file_path):
    result_dict = {}
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            key = row[0]
            values = row[1:]
            values = [float(value) for value in values]
            result_dict[key] = values
    return result_dict

def get_parameters(file_path):
    parameters = []
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        parameters = next(reader)[1:]
    return parameters

def simplify_outputs(answer, model_output):
    for i in range(len(model_output)):
        model_output[i] = {key: value for key, value in model_output[i].items() if answer[key][0] != -1}
    answer = {key: value for key, value in answer.items() if value[0] != -1}
    return answer, model_output

# ------------------------------------------------------------------------
# Functions for obtaining performance measures
# ------------------------------------------------------------------------
def get_accuracy(answer, models_outputs, ev_parameters):
    evaluated_parameters = []
    for parameter in ev_parameters:
        try:
            evaluated_parameters.append(parameters.index(parameter))
        except ValueError:
            print('parameter {parameter} not found')

    a = [[] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        for key, value in answer.items():
            vec_golden = [answer[key][ind] for ind in evaluated_parameters]
            vec_model = [models_outputs[model][key][ind] for ind in evaluated_parameters]
            a[model].append(1 - mean_squared_error(vec_golden, vec_model))

    return a


def get_auc(answer, models_outputs, ev_parameters):
    evaluated_parameters = []
    for parameter in ev_parameters:
        try:
            evaluated_parameters.append(parameters.index(parameter))
        except ValueError:
            print('parameter {parameter} not found')
    
    a = [[0] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        res = 0
        for param in evaluated_parameters:
            vec_golden = [val[param] for key, val in answer.items()]
            vec_model = [val[param] for key, val in models_outputs[model].items()]
            res += roc_auc_score(vec_golden, vec_model)
        a[model][0] = res/len(evaluated_parameters)
    
    return a


def get_fmeasure(answer, models_outputs, ev_parameters):
    evaluated_parameters = []
    for parameter in ev_parameters:
        try:
            evaluated_parameters.append(parameters.index(parameter))
        except ValueError:
            print(f'parameter {parameter} not found')
    
    a = [[0] for _ in range(len(models_outputs))]
    for model in range(len(models_outputs)):
        res = 0
        for param in evaluated_parameters:
            vec_golden = [val[param] for key, val in answer.items()]
            vec_model = [val[param] for key, val in models_outputs[model].items()]
            vec_model = [1 if x > 0.5 else 0 for x in vec_model]
            res += f1_score(vec_golden, vec_model)
        a[model][0] = res/len(evaluated_parameters)
    
    return a

# ------------------------------------------------------------------------
# Function to compare results of 2 models
# ------------------------------------------------------------------------
def euclidean_distance(vec1, vec2):
    return np.round(np.sqrt(np.sum((np.array(vec1) - np.array(vec2))**2)), 4)

def evaluate_by_parameters(golden, model1, model2, args):
    evaluated_parameters = []
    for parameter in args[0]:
        try:
            evaluated_parameters.append(parameters.index(parameter))
        except ValueError:
            print(f'parameter {parameter} not found')

    vec_golden = [golden[ind] for ind in evaluated_parameters]
    vec_model1 = [model1[ind] for ind in evaluated_parameters]
    vec_model2 = [model2[ind] for ind in evaluated_parameters]

    if(euclidean_distance(vec_model1, vec_golden) < euclidean_distance(vec_model2, vec_golden)):
        return 1
    elif(euclidean_distance(vec_model1, vec_golden) > euclidean_distance(vec_model2, vec_golden)):
        return -1
    else:
        return 0
    
def count_matches(vec1, vec2):
    return sum(1 for a, b in zip(vec1, vec2) if a == b)
    
def evaluate_binary(golden, model1, model2, args):
    evaluated_parameters = []
    for parameter in args[0]:
        try:
            evaluated_parameters.append(parameters.index(parameter))
        except ValueError:
            print('parameter {parameter} not found')

    vec_golden = [golden[ind] for ind in evaluated_parameters]
    vec_golden = [1 if x > 0.5 else 0 for x in vec_golden]
    vec_model1 = [model1[ind] for ind in evaluated_parameters]
    vec_model1 = [1 if x > 0.5 else 0 for x in vec_model1]
    vec_model2 = [model2[ind] for ind in evaluated_parameters]
    vec_model2 = [1 if x > 0.5 else 0 for x in vec_model2]

    if(count_matches(golden, vec_model1) > count_matches(golden, vec_model2)):
        print(vec_model1)
        print(vec_model2)
        print(vec_golden)
        print()
        return 1
    elif(count_matches(golden, vec_model1) < count_matches(golden, vec_model2)):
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
                if func_evaluate(val, model_output[first_model][key], model_output[second_model][key], args) == 1:
                    WTL[0] += 1
                elif func_evaluate(val, model_output[first_model][key], model_output[second_model][key], args) == 0:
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
    answer = csv_to_dict('datasets/toxic/test_labels.csv')
    parameters = get_parameters('datasets/toxic/test_labels.csv')
    model_output = [dict() for _ in range(len(model_names))]
    for i in range(len(model_names)):
        name = model_names[i]
        model_output[i] = csv_to_dict('datasets/toxic/models/' + name + '.csv')

    evaluated_parameters = ['toxic', 'severe_toxic', 'obscene', 'threat' , 'insult', 'identity_hate']
    #evaluated_parameters = ['toxic']
    answer, model_output = simplify_outputs(answer, model_output)

    accuracy = get_accuracy(answer, model_output, evaluated_parameters)
    output(accuracy, model_names, 'data/toxic/Results_Acc.csv')
    auc = get_auc(answer, model_output, evaluated_parameters)
    output(auc, model_names, 'data/toxic/Results_Auc.csv')
    fmeasure = get_fmeasure(answer, model_output, evaluated_parameters)
    output(fmeasure, model_names, 'data/toxic/Results_Fmeasure.csv')
    
    WTL = fill_wtl(answer, model_output, evaluate_binary, evaluated_parameters)
    output_wtl(WTL, model_names, 'data/toxic/WTL_toxic.csv')