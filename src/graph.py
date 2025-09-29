import glob
import os
import xarray as xr
import pandas as pd
import numpy as np
import yaml
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib
# matplotlib.use("Agg")
import itertools
import warnings
from CustomConciseDateFormatter import CustomConciseDateFormatter

from collections import defaultdict
from typing import Any, Dict, List, Tuple

def compute_bar_positions(
    x: np.ndarray, 
    series_num: int, 
    series_num_max: int
) -> tuple:
    """
    棒グラフ用の x 軸位置・幅・オフセットを計算する関数。

    引数:
        x: numpy.ndarray
            - datetime64 型またはその他の数値型の配列
        series_num: int
            - 現在描画中の系列番号（1始まり）
        series_num_max: int
            - 描画する系列の総数

    戻り値:
        - x_index: numpy.ndarray
            棒グラフを描く基準となる x 座標
        - width: float または np.timedelta64
            棒の幅
        - offset: float または np.timedelta64
            各系列の棒を左右にずらすためのオフセット

    挙動:
        1. x が datetime64 型の場合:
            - 隣接差分を計算
            - 差分が均一でなければ ValueError を発生
            - 棒の幅 width を差分の timedelta とする
            - series_num_max > 1 の場合、警告を表示（datetime軸に複数棒は推奨されない）
        2. x が datetime64 でない場合:
            - x_index は np.arange(len(x)) とする
            - width は 0.8 / series_num_max とする
        3. offset は (series_num - 1 - (series_num_max - 1) / 2) * width で計算

    使用例:
        x_index, width, offset = compute_bar_positions(x, series_num, series_num_max)
        ax.bar(x_index + offset, values, alpha=0.5, width=width, label=label_name)
    """
    if not np.issubdtype(x.dtype, np.datetime64):
        # 数値型の場合（通常の index ベース）
        x_index = np.arange(len(x))
        width = 0.8 / series_num_max
        offset = (series_num - 1 - (series_num_max - 1) / 2) * width
        return x_index, width, offset
    else:
        # datetime64 型の場合
        diffs = np.diff(x)
        if not np.all(diffs == diffs[0]):
            raise ValueError("刻みが均一ではありません")
        
        if series_num_max > 1:
            warnings.warn(
                "datetime64 軸に対して複数系列の棒グラフを並べると見づらくなる可能性があります",
                UserWarning
            )

        x_index = x
        width = diffs[0]  # 均一刻みの timedelta64
        offset = (series_num - 1 - (series_num_max - 1) / 2) * width
        return x_index, width, offset

def draw_graph(data_series, plot_setting, ax, plot, series_num, series_num_max, label_name):
    graph_type = plot["graph_type"]
    # x = data_series.coords[plot_setting["x"]].values
    x = np.unique(data_series.coords[plot_setting["x"]].values)
    dims_to_average = [d for d in data_series.dims if d != plot_setting["x"]]
    values = data_series.groupby(plot_setting["x"]).mean(dim=dims_to_average).values.flatten()

    if graph_type == "line":
        ax.plot(x, values, marker="o", linestyle="-", label=label_name)
    elif graph_type == "bar":
        x_index, width, offset = compute_bar_positions(x, series_num, series_num_max)
        ax.bar(x_index + offset, values, alpha=0.5, width=width, label=label_name)
        
        # ax.set_xticks(x_index)
        # ax.set_xticklabels(x)
    elif graph_type == "histgram":
        ax.hist(values, bins=20, alpha=0.5, label=label_name)
    elif graph_type == "heatmap":
        y = data_series.coords[plot["y"]].values
        X, Y = np.meshgrid(x, y)
        Z = data_series.values
        c = ax.pcolormesh(X, Y, Z, shading='auto')
        plt.colorbar(c, ax=ax)
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")