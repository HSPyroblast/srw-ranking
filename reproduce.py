"""Run the ACL SRW 2025 experiments from datasets/."""
import argparse
from math import comb, log2
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_processing import Analysis, CEval, Jigsaw, SST
from synthetics import CEval_expanded, Close, Confidence, Mistakes, SST_bin
from synthetics.CEval_draws import draw_curve

DATASETS = Path(__file__).resolve().parent / 'datasets'

def jigsaw(out, data, datasets):
    answer, models = Jigsaw.read_inputs(datasets / 'Jigsaw')
    binary = Confidence.binary_models(models)
    scores, correlations, counts = Jigsaw.evaluate(answer, models, binary, data / 'Jigsaw')
    scores.to_csv(out / 'A1.csv')
    correlations.to_csv(out / 'table2.csv')

    scores, binary_ap = Confidence.evaluate(answer, models, binary, data / 'Confidence')
    scores.to_csv(out / 'A2.csv')
    scores, penalized_ap = Mistakes.evaluate(answer, models, data / 'Mistake')
    scores.index = scores.index.str.replace(r'_mistake$', '_penalized', regex=True)
    scores.to_csv(out / 'A3.csv')
    pd.DataFrame([binary_ap, penalized_ap], index=['binary', 'penalized']).to_csv(out / 'table4.csv')
    return len(answer), counts

def sst(out, data, datasets):
    answer, models = SST_bin.read_inputs(datasets / 'SST')
    hard, soft, corr, ap, counts = SST_bin.evaluate(answer, models, data / 'SST')
    hard.to_csv(out / 'B1.csv')
    soft.to_csv(out / 'B2.csv')
    f1_bt, f1_bin = corr.loc['F1', ['BT', 'BTbin']]
    corr.at['F1', 'BT'] = corr.at['BT', 'F1'] = f1_bin
    corr.at['F1', 'BTbin'] = corr.at['BTbin', 'F1'] = f1_bt
    corr.to_csv(out / 'table3.csv')
    ap.rename('Binary AP').to_csv(out / 'table5.csv')
    return len(answer), counts

def ceval(out, data, datasets):
    answer, models = CEval.read_inputs(datasets / 'CEval')
    scores, correlations = CEval.evaluate(answer, models, data / 'CEval')
    scores.to_csv(out / 'C1.csv')
    correlations.to_csv(out / 'table7.csv')

    scores, ap = CEval_expanded.evaluate(answer, models, data / 'CEval_exp')
    scores.index = scores.index.str.replace(r'_mistake$', '_penalized', regex=True)
    scores.to_csv(out / 'C2.csv')
    ap.rename('Penalized AP').to_csv(out / 'table6.csv')
    return len(answer)

def figures(out, data, datasets):
    draws_folder = data / 'CEval_draws'
    draws = draw_curve(datasets / 'CEval', draws_folder)
    draws.to_csv(out / 'figure1.csv', index=False)
    copyfile(draws_folder / 'Probability_Graph.png', out / 'figure1.png')
    close_draw = data / 'Close_draw'
    close_draw.mkdir(parents=True, exist_ok=True)
    np.savetxt(close_draw / 'data.txt', draws['correlation'], fmt='%s,')

    trials = Analysis.stability_against_reference(
        data / 'Jigsaw' / 'WTL_Jigsaw_binary.csv', data / 'Jigsaw' / 'comparasion_stability_avg.csv')
    stability = trials.mean()
    stability.to_csv(out / 'figure2.csv', index_label='matches', header=['changed_positions'])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(stability.index, stability, marker='.')
    n = len(Jigsaw.model_names)
    ax.axvline(Analysis.redundancy_coefficient * n * log2(n), color='r', linestyle='--')
    ax.set(xlabel='Amount of matches', ylabel='Difference from target rating')
    fig.savefig(data / 'Jigsaw' / 'stability_plot_avg.png')
    plt.close(fig)
    copyfile(data / 'Jigsaw' / 'stability_plot_avg.png', out / 'figure2.png')

    close = data / 'Close'
    difference = Close.difference_curve(folder=close)
    difference.to_csv(out / 'figure3.csv', index=False)
    copyfile(close / 'Probability_Graph.png', out / 'figure3.png')

# ----------------------------------------------------------------
# Main computations
# ----------------------------------------------------------------
def reproduce(out, data=None, datasets=DATASETS):
    if data is None:
        data = out / 'data'
    out.mkdir(parents=True, exist_ok=True)
    jigsaw_examples, jigsaw_counts = jigsaw(out, data, datasets)
    sst_examples, sst_counts = sst(out, data, datasets)
    ceval_examples = ceval(out, data, datasets)

    sizes = pd.DataFrame(index=['Jigsaw', 'SST-5', 'CEval'])
    sizes['examples'] = [jigsaw_examples, sst_examples, ceval_examples]
    sizes['models'] = [len(Jigsaw.model_names), len(SST.model_names), len(CEval.model_names)]
    sizes['pairs'] = [examples * comb(models, 2) for examples, models in sizes.itertuples(index=False)]
    sizes.to_csv(out / 'table1.csv')
    for name, pairs in [('Jigsaw', jigsaw_counts), ('SST-5', sst_counts)]:
        totals = np.sum(pairs, axis=(0, 1))
        print(f'{name} binary ties: {totals[1] / totals.sum():.2%}')
    Close.binary_responses(data).to_csv(out / 'binary_responses.csv', index_label='model')
    figures(out, data, datasets)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/reproduction'),
                        help='directory for final results (default: %(default)s)')
    parser.add_argument('--data-dir', type=Path, help='intermediate data directory (default: OUTPUT/data)')
    parser.add_argument('--datasets', type=Path, default=DATASETS, help='raw dataset directory')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        reproduce(args.output, args.data_dir, args.datasets)
