import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy
import random
import math
import plotly.express as px
from evalica import bradley_terry, indexing, Winner
from scipy import stats
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from sklearn.metrics import average_precision_score
from crowdkit.aggregation import BradleyTerry
import csv

rng = np.random.default_rng(seed=27)
redundancy_coefficient = 12
scale = 10

# ----------------------------------------------------------------
# Get results
# ----------------------------------------------------------------
def output_csv(measure_array, names, file_name):
    fl = open(file_name, 'w', newline="\n", encoding="utf-8")
    writer = csv.writer(fl)
    m_str = [" "]
    for i in range(len(names)):
        m_str.append(names[i])
    writer.writerow(m_str)

    for row in range(len(measure_array)):
        out = [names[row]]
        for col in range(len(measure_array[row])):
            out.append(measure_array[row][col])
        writer.writerow(out)
    fl.close()
    
# ----------------------------------------------------------------
# Transform Win-Tie-Lose Table in pairwise comparison
# ----------------------------------------------------------------
def WTL_to_pairs(file, limit=-1, redundancy_coefficient=12, *, generator=None):
    generator = rng if generator is None else generator
    input_df = pd.read_csv(file)
    headers = input_df.columns.tolist()
    headers = [header for header in headers if header.strip()]
    input_df.index = headers

    if(limit == -1):
        n = len(headers)
        limit = int(n*math.log2(n)*redundancy_coefficient)
        limit = max(1000, limit)

    data = []
    for row, column in product(headers, repeat=2):
        if input_df.index.get_loc(row) < input_df.index.get_loc(column):
            wtl = [int(elem) for elem in input_df.loc[row, column][1:-1].split(",")]
            matches = wtl[0] + wtl[1] + wtl[2]
            if (matches < limit):
                for i in range(wtl[0]):
                    data.append((row, column, row))
                for i in range(wtl[2]):
                    data.append((row, column, column))
            else:
                for random_number in generator.integers(low=1, high=matches+1, size=limit):
                    if (random_number <= wtl[0]):
                        data.append((row, column, row))
                    if (random_number > wtl[0] + wtl[1]):
                        data.append((row, column, column))

    return pd.DataFrame(data, columns=['left', 'right', 'label'])



def WTL_to_pairs_with_ties(file, limit=-1, redundancy_coefficient=12, *, generator=None, exhaustive_ties=True, resample=False):
    generator = rng if generator is None else generator
    input_df = pd.read_csv(file)
    headers = input_df.columns.tolist()
    headers = [header for header in headers if header.strip()]
    input_df.index = headers

    if(limit == -1):
        n = len(headers)
        limit = int(n*math.log2(n)*redundancy_coefficient)
        limit = max(1000, limit)

    data = []

    for row, column in product(headers, repeat=2):
        if input_df.index.get_loc(row) < input_df.index.get_loc(column):
            wtl = [int(elem) for elem in input_df.loc[row, column][1:-1].split(",")]
            matches = wtl[0] + wtl[1] + wtl[2]
            if matches == 0 or (matches < limit and not resample):
                for i in range(wtl[0]):
                    data.append((row, column, Winner.X))
                for i in range(wtl[1] if exhaustive_ties else 0):
                    data.append((row, column, Winner.Draw))
                for i in range(wtl[2]):
                    data.append((row, column, Winner.Y))
            else:
                for random_number in generator.integers(low=1, high=matches+1, size=limit):
                    if (random_number <= wtl[0]):
                        data.append((row, column, Winner.X))
                    elif (random_number > wtl[0] + wtl[1]):
                        data.append((row, column, Winner.Y))
                    else:
                        data.append((row, column, Winner.Draw))
    
    df = pd.DataFrame(data, columns=['left', 'right', 'label'])

    return df

# ----------------------------------------------------------------
# Build ranking based on mean values
# ----------------------------------------------------------------
def mean_ranking(file, outfile, *, verbose=True):
    df = pd.read_csv(file)
    df = df.mean()
    df = df.sort_values(ascending=False)
    df = df.to_frame().reset_index()
    df.columns = ['Model', 'Score']
    df.to_csv(outfile, index=False)
    if verbose:
        print(df)
    return df

# ----------------------------------------------------------------
# Build mean values plot
# ----------------------------------------------------------------
def mean_plot(file, outfile, xlabel='Models', ylabel='Accuracy', title='Mean values'):
    df = pd.read_csv(file)
    df = df.mean()
    fig, ax = plt.subplots(figsize=(15, 10))
    bars = ax.bar(df.index, df.values, color=['skyblue' if val != max(df) else 'blue' for val in df], edgecolor='black')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}', xy=(bar.get_x() + bar.get_width() / 2, height), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom')

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(outfile)
    #plt.show()

# ----------------------------------------------------------------
# Build Deviation plot (Prabably need refactor to support labels input)
# ----------------------------------------------------------------
def deviation_plot(file, outfile, xlabel='Models', ylabel='Accuracy', title='Deviations'):
    df = pd.read_csv(file)
    df = df.std()
    fig, ax = plt.subplots(figsize=(15, 10))
    bars = ax.bar(df.index, df.values, color=['skyblue' if val != min(df) else 'blue' for val in df], edgecolor='black')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}', xy=(bar.get_x() + bar.get_width() / 2, height), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom')

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(outfile)
    #plt.show()

# ----------------------------------------------------------------
# Functions to compute Bradely Terry rankings
# ----------------------------------------------------------------
# With Crowdkit
def output_bradley_terry(file, outfile):
    df = WTL_to_pairs(file)
    result = BradleyTerry(n_iter=20).fit_predict(df)
    result = result.sort_values(ascending=False)
    result.to_csv(outfile, index=True)
    print(result)
    return result

def calculate_bradley_terry(df):
    return BradleyTerry(n_iter=20).fit_predict(df)

# With Evalica
def output_bradley_terry_evalica(file, outfile):
    df = WTL_to_pairs_with_ties(file)
    result = bradley_terry(df['left'], df['right'], df['label'], limit=100)
    result.scores.sort_values(ascending=False)
    result.scores.to_csv(outfile, index=True)
    print(result.scores)
    return result.scores

def calculate_bradley_terry_evalica(df, index=None):
    if(index is None):
        return bradley_terry(df['left'], df['right'], df['label'], limit=100).scores
    return bradley_terry(df['left'], df['right'], df['label'], limit=100, index=index).scores

def rankings(names, wtl_file, folder=None, suffix='', seed=29):
    generator = np.random.default_rng(seed)
    limit = max(100, int(redundancy_coefficient * len(names) * math.log2(len(names))))
    crowd_pairs = WTL_to_pairs(wtl_file, limit, generator=generator)
    evalica_pairs = WTL_to_pairs_with_ties(wtl_file, limit, generator=generator, exhaustive_ties=False)
    index = {name: i for i, name in enumerate(names)}
    crowd = calculate_bradley_terry(crowd_pairs).reindex(names)
    evalica = calculate_bradley_terry_evalica(evalica_pairs, index).reindex(names)
    if folder is not None:
        crowd.sort_values(ascending=False).to_csv(folder / f'Ranking_Bradley_Terry{suffix}.csv')
        evalica.sort_values(ascending=False).to_csv(folder / f'Ranking_Bradley_Terry_Evalica{suffix}.csv')
    return {crowd.name: crowd, evalica.name: evalica}

def rankings_from_counts(names, counts, folder, suffix=''):
    with TemporaryDirectory() as temp:
        wtl_file = Path(temp) / 'WTL.csv'
        output_csv(counts, names, wtl_file)
        return rankings(names, wtl_file, folder, suffix)

# ----------------------------------------------------------------
# Function to compute spearman correlation coefficient
# ----------------------------------------------------------------
def spearman_correlation(file_array, names, output_file):
    n = len(file_array)
    ranking_array = []
    for i in range(n):
        df = pd.read_csv(file_array[i])
        ranking = []
        if (len(df.columns) == 2 and df.columns[0].startswith('Unnamed:')):
            # If csv is already ranking
            ranking = df.sort_values(by=df.columns[0]).iloc[:, 1].to_numpy()
        else:
            # Otherwise take mean values
            ranking = (df.mean()).sort_index().to_numpy()
        ranking_array.append(ranking)

    correlation = np.zeros((n, n))
    for i in range(n):
        correlation[i][i] = 1
        for j in range(i+1, n):
            res = stats.spearmanr(ranking_array[i], ranking_array[j])
            correlation[i][j] = np.round(res.correlation, 4)
            correlation[j][i] = np.round(res.correlation, 4)
    output_csv(correlation, names, output_file)

# ----------------------------------------------------------------
# Functions to compute bootstrap confidence intervals
# ----------------------------------------------------------------
def group_ap(scores, copies_positive=False):
    labels = np.arange(len(scores)) < len(scores) // 2
    if copies_positive:
        labels = ~labels
    return average_precision_score(labels, scores)

def bt_ap_interval(wtl_file, names, trials=1000):
    generator = np.random.default_rng(27)
    index = {name: i for i, name in enumerate(names)}
    values = []
    for _ in range(trials):
        pairs = WTL_to_pairs_with_ties(wtl_file, generator=generator, resample=True)
        scores = calculate_bradley_terry_evalica(pairs, index)
        values.append(group_ap(scores.reindex(names)))
    return np.quantile(values, [0.025, 0.975])

def get_bootstrap_result(battles, func_compute_elo, num_round):
    rows = []
    for i in range(num_round):
        rows.append(func_compute_elo(battles.sample(frac=1.0, replace=True)))
    df = pd.DataFrame(rows)
    return df

# Using Student Distribution
def confidence_interval(data, confidence):
    mean = np.mean(data)
    std_error = np.std(data) / np.sqrt(len(data))
    t_value = stats.t.ppf(confidence, len(data) - 1)
    error = t_value * std_error
    return mean, error

def bootstrap_scores(battles, func_compute_elo, num_round, title):
    bootstrap_result = get_bootstrap_result(battles, func_compute_elo, num_round)
    df = pd.DataFrame(columns=['model', 'mean', 'error', 'rating_rounded'])
    for col in bootstrap_result.columns:
        column = bootstrap_result[col].to_numpy()
        mean, error = confidence_interval(column, 0.95)
        rating_rounded = np.round(mean, 4)
        row = [col, mean, error, rating_rounded]
        df.loc[len(df)] = row

    fig = px.scatter(df, x='model', y='mean', error_y='error',
                     error_y_minus='error', text='rating_rounded',
                     title=title)
    fig.update_layout(xaxis_title="Model", yaxis_title="Rating",
                      height=600)

    #fig.show()
    return fig

# ----------------------------------------------------------------
# Functions to compute stability of the comparisons
# ----------------------------------------------------------------
def comparison_stability(file, outfile, func, l, r):
    results = []
    prev = []
    index = None

    for i in range(l, r + 1, scale):
        df = WTL_to_pairs_with_ties(file, i)

        if(index is None):
            _, _, index = indexing(df['left'], df['right'])

        new = []
        if(func == calculate_bradley_terry_evalica):
            new = func(df, index).sort_values(ascending=False)
        else:
            new = func(df).sort_values(ascending=False)

        new = new.index.to_list()
        if (len(prev) == 0):
            results.append(len(new))
        else:
            k = 0
            for j in range(len(new)):
                if (new[j] != prev[j]):
                    k += 1
            results.append(k)
        prev = new
    results = pd.Series(results)
    results.to_csv(outfile, index=True)
    return results

def stability_against_reference(file, outfile, min_matches=10, max_matches=1000, trials=100):
    generator = np.random.default_rng(27)
    reference_pairs = WTL_to_pairs_with_ties(file, 1_000_000, generator=generator)
    _, _, index = indexing(reference_pairs['left'], reference_pairs['right'])
    reference = calculate_bradley_terry_evalica(reference_pairs, index).sort_values(ascending=False).index
    sizes = range(min_matches, max_matches + 1, scale)
    results = []
    for _ in range(trials):
        changed_positions = []
        for size in sizes:
            pairs = WTL_to_pairs_with_ties(file, size, generator=generator)
            order = calculate_bradley_terry_evalica(pairs, index).sort_values(ascending=False).index
            changed_positions.append(int(np.count_nonzero(order != reference)))
        results.append(changed_positions)
    pd.Series(results).to_csv(outfile, index=True)
    return pd.DataFrame(results, columns=sizes)

def stability_plot(file, outfile):
    df = pd.read_csv(file)
    df = df.iloc[:, 1]
    plt.plot(df, marker='.')
    plt.axvline(x=max(df)*math.log2(max(df))*redundancy_coefficient/scale, color='r', linestyle='--')
    plt.savefig(outfile)
    plt.show()

def stability_plot_mean(file, outfile):
    df = pd.read_csv(file)

    s = 0
    a = []
    for i in range(len(df)):
        s += df.iloc[i, 1]
        a.append(s/(i+1))
    
    plt.plot(a, marker='.')
    x_line = df.iloc[0, 1]*math.log2(df.iloc[0, 1])*redundancy_coefficient/scale
    print(x_line)
    plt.axvline(x=x_line, color='r', linestyle='--')
    y_intersection = np.interp(x_line, df.iloc[:, 0], a)
    plt.plot(x_line, y_intersection, 'ro')
    plt.text(x_line, y_intersection, f'{y_intersection:.2f}', color='red', fontsize=12, ha='right')
    plt.savefig(outfile)
    #plt.show()

# ----------------------------------------------------------------
# Analyze data sets
# ----------------------------------------------------------------
def analysis_exam():
    output_bradley_terry('data/Science_exam/WTL_exam.csv', "data/Science_exam/Ranking_Bradley_Terry.csv")
    output_bradley_terry_evalica('data/Science_exam/WTL_exam.csv', "data/Science_exam/Ranking_Bradley_Terry_Evalica.csv")
    
    mean_plot('data/Science_exam/Results_Acc.csv', 'data/Science_exam/Acc_mean_plot.png')
    deviation_plot('data/Science_exam/Results_Acc.csv', 'data/Science_exam/Acc_deviation_plot.png')
    
    spearman_correlation(
        ['data/Science_exam/Results_Acc.csv', 'data/Science_exam/Results_Map3.csv', 'data/Science_exam/Ranking_Bradley_Terry_Evalica.csv'],
        ['Accuracy', 'Map3', 'Bradley Terry'],
        'data/Science_exam/Spearman_Correlation.csv')

    mean_ranking('data/Science_exam/Results_Acc.csv', 'data/Science_exam/Ranking_Acc.csv')
    mean_ranking('data/Science_exam/Results_Map3.csv', 'data/Science_exam/Ranking_Map3.csv')

    battles = WTL_to_pairs('data/Science_exam/WTL_exam.csv')
    bootstrap_scores(battles, calculate_bradley_terry, 100, 'Bootstrap of Bradely Terry Elo Rating')

    comparison_stability('data/Science_exam/WTL_exam.csv', 'data/Science_exam/comparasion_stability.csv', calculate_bradley_terry_evalica, 10, 200)
    stability_plot_mean('data/Science_exam/comparasion_stability.csv', 'data/Science_exam/Stability_plot_mean.png')


def analysis_default(folder_name):
    folder = f"data/{folder_name}/"
    output_bradley_terry(folder + f'WTL_{folder_name}.csv', folder + "Ranking_Bradley_Terry.csv")
    output_bradley_terry_evalica(folder + f'WTL_{folder_name}.csv', folder + "Ranking_Bradley_Terry_Evalica.csv")
    
    #mean_plot(folder + 'Results_Acc.csv', folder + 'Acc_mean_plot.png')
    #deviation_plot(folder + 'Results_Acc.csv', folder + 'Acc_deviation_plot.png')
    
    #spearman_correlation(
    #    [folder + 'Results_Acc.csv', folder + 'Results_Auc.csv', folder + 'Results_Fmeasure.csv', folder + 'Ranking_Bradley_Terry_Evalica.csv'],
    #    ['Accuracy', 'ROC-AUC', 'Fmeasure', 'Bradley Terry'],
    #    folder + 'Spearman_Correlation.csv')
    
    mean_ranking(folder + 'Results_Acc.csv', folder + 'Ranking_Acc.csv')
    #mean_ranking(folder + 'Results_Auc.csv', folder + 'Ranking_Auc.csv')
    mean_ranking(folder + 'Results_Fmeasure.csv', folder + 'Ranking_Fmeasure.csv')

    #battles = WTL_to_pairs(folder + f'WTL_{folder_name}.csv')
    #bootstrap_scores(battles, calculate_bradley_terry, 100, 'Bootstrap of Bradely Terry Elo Rating')

    comparison_stability(folder + f'WTL_{folder_name}.csv', folder + 'comparasion_stability.csv', calculate_bradley_terry_evalica, 10, 1000)
    stability_plot_mean(folder + 'comparasion_stability.csv', folder + 'Stability_plot_mean.png')

def analysis_CEval(eval_method):
    folder = f"data/CEval/"
    output_bradley_terry(folder + f'WTL_{eval_method}.csv', folder + f'Ranking_Bradley_Terry_{eval_method}.csv')
    output_bradley_terry_evalica(folder + f'WTL_{eval_method}.csv', folder + f'Ranking_Bradley_Terry_Evalica_{eval_method}.csv')
    mean_ranking(folder + f'Results_{eval_method}.csv', folder + f'Ranking_{eval_method}.csv')

    #spearman_correlation(
    #    [folder + f'Results_Acc_{eval_method}.csv', folder + f'Ranking_Bradley_Terry_Evalica_{eval_method}.csv'],
    #    ['Accuracy', 'Bradley Terry', ],
    #    folder + 'Spearman_Correlation.csv')
    spearman_correlation(
        [folder + 'Results_Acc_edit_distance.csv', folder + f'Ranking_Bradley_Terry_Evalica_{eval_method}.csv', folder + 'Results_wer.csv', folder + 'Results_chrF.csv'],
        ['Edit_distance', 'Bradley Terry', 'Word error rate', 'chrF'],
        folder + 'Spearman_Correlation.csv')
    #mean_ranking(folder + f'Results_Acc_{eval_method}.csv', folder + f'Ranking_Acc_{eval_method}.csv')

    #battles = WTL_to_pairs(folder + f'WTL_{eval_method}.csv')
    #bootstrap_scores(battles, calculate_bradley_terry, 100, 'Bootstrap of Bradely Terry Elo Rating')

    #comparison_stability(folder + f'WTL_{eval_method}.csv', folder + 'comparasion_stability.csv', calculate_bradley_terry_evalica, 10, 1000)
    #stability_plot_mean(folder + 'comparasion_stability.csv', folder + 'Stability_plot_mean.png')

# ----------------------------------------------------------------
# Main computations
# ----------------------------------------------------------------
if __name__ == '__main__':
    #analysis_default('abalone')
    #analysis_default('toxic')
    #analysis_default('Jigsaw')
    #analysis_exam()
    #analysis_default('Close')
    #analysis_default('Confidence')
    #analysis_default('Mistake')
    analysis_CEval('chrF')
    #analysis_default('SST')
