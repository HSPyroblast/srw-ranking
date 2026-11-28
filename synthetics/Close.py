from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np

from data_processing.Jigsaw import get_accuracy, get_auc, get_fmeasure, fill_wtl, output, output_wtl, evaluate_binary, score_models
from data_processing.Analysis import calculate_bradley_terry, WTL_to_pairs

rng = np.random.default_rng(seed=23)

def generate_random_bynary(num_samples, num_models, generator=None):
    generator = rng if generator is None else generator
    data = generator.integers(0, 2, size=(num_samples, num_models+1))
    golden = {i: data[i][0] for i in range(num_samples)}
    model_output = [dict() for _ in range(num_models)]
    for i in range(1, num_models + 1):
        for j in range(num_samples):
            model_output[i - 1][j] = data[j][i]
    return golden, model_output

def generate_draw(num_samples, prob, generator=None):
    generator = rng if generator is None else generator
    golden = {i: generator.integers(0, 2) for i in range(num_samples)}
    num_models = len(prob)
    model_output = [dict() for _ in range(num_models)]
    for i in range(num_models):
        for j in range(num_samples):
            if generator.random() > prob[i]:
                model_output[i][j] = 1 - golden[j]
            else:
                model_output[i][j] = golden[j]
    return golden, model_output

def generate(num_samples, num_models, prob=[], generator=None):
    if(len(prob) > 0):
        golden, model_output = generate_draw(num_samples, prob, generator)
    else:
        golden, model_output = generate_random_bynary(num_samples, num_models, generator)
    return golden, model_output


def bradley_terry_diff(num_samples, num_tests, start, step, *, folder=Path('data/Close'), return_trials=False, save_curve=False):
    if num_tests < 1:
        raise ValueError('num_tests must be positive')
    generator = np.random.default_rng(23)
    sampler = np.random.default_rng(29)
    wtl_file = folder / 'WTL_Close.csv'
    rows = []
    num_models = 2
    model_names = [f'Model{i}' for i in range(num_models)]
    res = {}
    log = []
    for e in np.arange(0, 1-start, step):
        prob = [start, start + e]
        cnt = 0
        for test in range(num_tests):
            golden, model_output = generate(num_samples, num_models, prob, generator)
            WTL = fill_wtl(golden, model_output, evaluate_binary)
            output_wtl(WTL, model_names, wtl_file)
            battles = WTL_to_pairs(wtl_file, limit=100, generator=sampler)
            bt = calculate_bradley_terry(battles)
            if bt.empty:
                break
            if bt['Model1'] > bt['Model0']:
                cnt += 1
        if bt.empty:
            print(f"Figure 3: no Bradley–Terry scores at delta={e:g}, trial {test + 1}/{num_tests}")
            rows.append((e, np.nan, test, num_tests))
            break
        res[tuple(prob)] = cnt / num_tests
        rows.append((e, res[tuple(prob)], num_tests, num_tests))
        line = f'Probability: {[round(float(p), 4) for p in prob]} - Correct:{round(cnt/num_tests, 4)}'
        print(line)
        if save_curve:
            log.append(line)
    if save_curve:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'Probabilities.txt').write_text(''.join(line + '\n' for line in log))
        output_dict(res, folder / 'Probabilities.csv')
        build_graph(folder / 'Probabilities.csv', folder / 'Probability_Graph.png')
    if return_trials:
        return pd.DataFrame(rows, columns=['difference', 'correct_ranking', 'defined_trials', 'trials'])
    return res

def difference_curve(num_samples=5000, num_tests=1000, start=.9, step=.001, *, folder=None):
    if folder is None:
        with TemporaryDirectory() as temp:
            return bradley_terry_diff(num_samples, num_tests, start, step, folder=Path(temp), return_trials=True)
    return bradley_terry_diff(num_samples, num_tests, start, step, folder=folder, return_trials=True, save_curve=True)


def output_dict(data, file):
    with open(file, 'w') as file:
        for prob, value in data.items():
            file.write(f'{prob[0]},{prob[1]},{value}\n')
        
def build_graph(file, outfile='data/Close/Probability_Graph.png'):
    import matplotlib.pyplot as plt
    data = {}
    with open(file, 'r') as f:
        for line in f:
            elements = line.strip().split(',')
            prob = tuple(map(float, elements[:2]))
            value = float(elements[2])
            data[prob] = value

    delta_values = [prob[1] - prob[0] for prob in data.keys()]
    probabilities = list(data.values())

    plt.figure(figsize=(10, 6))
    plt.plot(delta_values, probabilities, marker='o', linestyle='-', color='b')
    plt.title('Dependence of Probability on Difference (delta)')
    plt.xlabel('Difference')
    plt.ylabel('Probability')
    plt.grid(True)
    plt.savefig(outfile)
    plt.close()

def binary_responses(data):
    frames = []
    names = ['model_1', 'model_2', 'model_3']
    for size, folder in [(1000, data / 'Close_random_1000'), (100_000, data / 'Close_random')]:
        answer, model_output = generate_random_bynary(size, len(names), np.random.default_rng(23))
        frame = score_models(answer, model_output, names, folder / 'WTL_Close.csv', binary_accuracy=True)
        frame.insert(0, 'examples', size)
        frames.append(frame)
        rho = frame['Acc'].corr(frame['BT'], method='spearman')
        print(f'Binary responses ({size}): Acc–BT Spearman = {rho:+.2f}')
    return pd.concat(frames)


if __name__ == '__main__':
    num_models = 2
    num_samples = 5000
    prob = [0.89, 0.9, 0.91]

    golden, model_output = generate(num_samples, num_models, prob)
    model_names = [f'Model{i}' for i in range(len(model_output))]

    accuracy = get_accuracy(golden, model_output)
    output(accuracy, model_names, 'data/Close/Results_Acc.csv')
    auc = get_auc(golden, model_output)
    output(auc, model_names, 'data/Close/Results_Auc.csv')
    fmeasure = get_fmeasure(golden, model_output)
    output(fmeasure, model_names, 'data/Close/Results_Fmeasure.csv')

    WTL = fill_wtl(golden, model_output, evaluate_binary)
    output_wtl(WTL, model_names, 'data/Close/WTL_Close.csv')

    bradley_terry_diff(num_samples, 1000, 0.9, 0.001, save_curve=True)
