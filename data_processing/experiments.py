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
from crowdkit.aggregation import BradleyTerry
import csv

rng = np.random.default_rng(seed=27)
redundancy_coefficient = 12
scale = 10

def WTL_to_pairs(file, limit=-1):
    input_df = pd.read_csv(file)
    headers = input_df.columns.tolist()
    headers = [header for header in headers if header.strip()]
    input_df.index = headers

    if(limit == -1):
        n = len(headers)
        limit = int(n*math.log2(n)*redundancy_coefficient)
        limit = max(100, limit)

    df1 = pd.DataFrame(columns=['left', 'right', 'label'])
    df2 = pd.DataFrame(columns=['left', 'right', 'label'])
    for row, column in product(headers, repeat=2):
        if input_df.index.get_loc(row) < input_df.index.get_loc(column):
            wtl = [int(elem) for elem in input_df.loc[row, column][1:-1].split(",")]
            matches = wtl[0] + wtl[1] + wtl[2]
            if (matches < limit):
                for i in range(wtl[0]):
                    df1.loc[len(df1)] = [row, column, row]
                    df2.loc[len(df2)] = [row, column, Winner.X]
                for i in range(wtl[2]):
                    df1.loc[len(df1)] = [row, column, column]
                    df2.loc[len(df2)] = [row, column, Winner.Y]
            else:
                for i in range(limit):
                    random_number = rng.integers(low=1, high=matches+1)
                    if (random_number <= wtl[0]):
                        df1.loc[len(df1)] = [row, column, row]
                        df2.loc[len(df2)] = [row, column, Winner.X]
                    if (random_number > wtl[0] + wtl[1]):
                        df1.loc[len(df1)] = [row, column, column]
                        df2.loc[len(df2)] = [row, column, Winner.Y]

    return df1, df2

def calculate_bradley_terry(df):
    return BradleyTerry(n_iter=20).fit_predict(df)

def calculate_bradley_terry_evalica(df):
    return bradley_terry(df['left'], df['right'], df['label'], limit=100).scores

if __name__ == '__main__':
    df1, df2 = WTL_to_pairs('data/toxic/WTL_toxic.csv', 1)
    
    for i in range(len(df1)):
        print(df1.iloc[i])
        print(df2.iloc[i])
        print()

    result1 = calculate_bradley_terry(df1)
    result1 = result1.sort_values(ascending=False)
    print(result1)

    result2 = calculate_bradley_terry_evalica(df2)
    result2.sort_values(ascending=False)
    print(result2)