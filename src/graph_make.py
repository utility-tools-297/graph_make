##
# ・一つの軸に複数の軸ラベルを多層に表示できるようにしたい
# ・差分のグラフを出せるようにしたい
# ・文字大きさを考慮したレイアウト調整
# ・違う種類のグラフを上下に並べる
# ・設定のyamlを作るGUIを作る
# 　・先にデータを読み取って、選択肢を出す
# 　・様々な組み合わせをGUIで選択できるようにする
# ・作成グラフのイメージも出す
# ・methodの実験管理。gitのコミットIDを保存する
# ・対象データはフォルダ選択か、何かいいい感じに選択できるようにする
# 　・単一ファイル選択、複数ファイル選択、フォルダ下、フォルダ以下全て
# 　・選択されたファイルのDataArray名を一覧表示して、選択できるようにする
##

"""グラフ作成ツール
- 概要
    - 大量にあるデータから、任意の区分で比較しながらグラフを作成する
- 仕様
    - 区分は複数指定でき、グラフ全体、subplotの行・列、系列ごとに分けられる
    - グラフの種類は折れ線、棒、ヒストグラム、ヒートマップなど
    - グラフの設定はYAML形式で記述し、複数のグラフを一括で作成できる
    - グラフのフォントやサイズなどの一般設定もYAML形式で記述できる
    - 入力データはxarray.DataArray形式で、各種区分は補助座標として持つ
- 処理の流れ
    - データの選択
        - ncファイルを読み込みでは、単一ファイル選択、複数ファイル選択、フォルダ下のファイル選択、フォルダ以下全てのファイル選択が可能とする
        - 読み込んだncファイルの概要をGUI上で確認できるようにする
            - 
        - 読み込んだncファイルをDataArrayリストで管理
        - 

    
"""

import glob
import os
import xarray as xr
import pandas as pd
import numpy as np
import streamlit as st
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

from graph import draw_graph

def merge_dataarrays_by_name(
    dataarrays: List[xr.DataArray],
) -> Tuple[Dict[str, xr.DataArray], Dict[str, Dict[Any, Dict[str, List[Any]]]]]:
    """
    同じ name を持つ複数の xarray.DataArray を method 次元で統合する。

    概要（平易な説明）
    ------------------
    複数の DataArray を受け取り、まず `da.name` が同じものごとにグループ化します。
    各グループについて、もし DataArray が "method" 次元を持っていれば、method の値ごとに分割して扱います。
    次に、method を除く全ての次元について「全 method に共通する座標（内部結合）」で切り出し、
    切り出した DataArray を method 次元で連結して 1 つの DataArray にまとめます。
    また、どの method がどの次元でどの座標値を欠いているかを `missing_info` として記録します。

    詳細な処理（番号はコード中のコメントと対応）
    1. name ごとにグループ化する。
    2. そのグループ内で "method" があれば method 値ごとに分割（method 無しは None として扱う）。
    3. method 以外の全次元名を集め、各次元について
       - (a) 全ての method の和集合（all_coords）
       - (b) 全ての method の共通集合（common_coords）
       を作る。
    4. 各 method ごとに、all_coords と比較して不足している座標値があれば missing_info に記録する。
    5. common_coords で各 DataArray を切り出し（内部結合）、必要なら method 次元を付与してリスト化する。
    6. リストを method 次元で連結して結果に格納する（method が無い単独の DataArray はそのまま返す）。

    Parameters
    ----------
    dataarrays : list of xr.DataArray
        結合対象の DataArray のリスト。

    Returns
    -------
    merged_dict : dict
        { name: xr.DataArray } — 結合後の DataArray を name ごとに格納した辞書。
        - 複数 method がある場合は "method" 次元で連結された DataArray。
        - method が存在せず 1 つだけなら元の DataArray をそのまま格納。
    missing_info : dict
        { name: { method: { dim: [不足値リスト] } } } — 各 name と各 method ごとの不足座標を記録。

    Notes
    -----
    - 本関数は「内部結合（intersection）」を行います。外部結合（union で NaN 埋め）にしたい場合は
      オプションを追加するか、外部結合用の別関数を用意してください。
    - 戻り値の missing_info により、どの method がどの dim のどの座標を欠いていたかが分かります。
    """

    merged_dict: Dict[str, xr.DataArray] = {}
    missing_info: Dict[str, Dict[Any, Dict[str, List[Any]]]] = defaultdict(dict)

    # ---------------------------------------------------------------------
    # 1) name ごとにグループ化
    name_to_dataarrays: Dict[str, List[xr.DataArray]] = defaultdict(list)
    for da in dataarrays:
        name_to_dataarrays[da.name].append(da)

    # ---------------------------------------------------------------------
    # 2) 各 name グループを処理
    for name, da_list in name_to_dataarrays.items():
        # 2.1) method 値ごとに分割して保持（method が無ければ None キー）
        method_to_da: Dict[Any, xr.DataArray] = {}
        for da in da_list:
            if "method" in da.dims:
                # method の各値ごとに sub-DataArray を作る
                for m in da.coords["method"].values:
                    sub_da = da.sel(method=m).squeeze("method")
                    method_to_da[m] = sub_da
            else:
                # method 次元が無い DataArray を None キーで格納
                method_to_da[None] = da

        # 2.2) method を除く全次元名を収集
        all_dims = set()
        for sub_da in method_to_da.values():
            all_dims.update(sub_da.dims)
        merge_dims = [d for d in all_dims if d != "method"]

        # -----------------------------------------------------------------
        # 3) 各次元について union（all_coords）と intersection（common_coords）を計算
        all_coords: Dict[str, List[Any]] = {}
        common_coords: Dict[str, List[Any]] = {}
        for dim in merge_dims:
            sets = [
                set(sub_da.coords[dim].values)
                for sub_da in method_to_da.values()
                if dim in sub_da.dims
            ]
            # union（全体の座標）と intersection（共通座標）をそれぞれソートして保持
            all_coords[dim] = sorted(set.union(*sets))
            common_coords[dim] = sorted(set.intersection(*sets))

        # -----------------------------------------------------------------
        # 4) 各 method ごとに不足座標を missing_info に記録
        for m, sub_da in method_to_da.items():
            missing: Dict[str, List[Any]] = {}
            for dim in merge_dims:
                da_coords = set(sub_da.coords[dim].values)
                missing_vals = sorted(list(set(all_coords[dim]) - da_coords))
                if missing_vals:
                    missing[dim] = missing_vals
            if missing:
                missing_info[name][m] = missing

        # -----------------------------------------------------------------
        # 5) 共通座標で切り出し（内部結合）して method 次元 を追加（必要なら）
        da_sliced: List[xr.DataArray] = []
        for m, sub_da in method_to_da.items():
            # 共通座標で slice（存在しない次元は sel から除外）
            sel = {dim: common_coords[dim] for dim in merge_dims}
            sliced = sub_da.sel(**sel)

            # method が None でなければ method 次元を追加（concat に備える）
            if m is not None:
                sliced = sliced.expand_dims("method")
                sliced = sliced.assign_coords(method=[m])
            da_sliced.append(sliced)

        # -----------------------------------------------------------------
        # 6) 最終結合：method が無い単独要素だけならそのまま返し、
        #    そうでなければ method 次元で concat
        if len(da_sliced) == 1 and None in method_to_da:
            merged_dict[da_sliced[0].name] = da_sliced[0]
        else:
            merged = (
                xr.concat(da_sliced, dim="method")
                if len(da_sliced) > 1
                else da_sliced[0]
            )
            merged_dict[merged.name] = merged

    return merged_dict, dict(missing_info)

def summarize_dataarrays(da_dict):
    """
    DataArray 辞書の中身を表形式にまとめる。

    Parameters
    ----------
    da_dict : dict[str, xr.DataArray]

    Returns
    -------
    pd.DataFrame
        name を行に、座標や単位を列にしたテーブル
    """
    rows = []
    for name, da in da_dict.items():
        row = {
            "名前": name,
            "次元": str(list(da.dims)),
            "形状": str(da.shape),
            "単位": da.attrs.get("unit", "-"),
            "ラベル": da.attrs.get("label_name", "-"),
        }
        # 各座標について詳細を追記
        for dim in da.dims:
            coords = da.coords[dim].values
            row[f"{dim} 長さ"] = len(coords)
            # row[f"{dim} 要素例"] = str(coords[:5]) + ("..." if len(coords) > 5 else "")
        rows.append(row)
    return pd.DataFrame(rows)

def make_dim_presence_table(data_dict, dim):
    """指定した次元(dim)ごとの要素有無をパターンでまとめた表を作る"""
    da_values = {}
    all_values = set()
    for name, da in data_dict.items():
        if dim in da.dims:
            vals = set(da.coords[dim].values)
        else:
            vals = set()
        da_values[name] = vals
        all_values.update(vals)

    # データごとの要素の True/False 配列
    pattern_dict = {}
    for name, vals in da_values.items():
        pattern = tuple(val in vals for val in sorted(all_values))
        pattern_dict[name] = pattern

    # パターンごとにグループ化
    unique_patterns = list({v for v in pattern_dict.values()})
    columns = [f"group{i+1}" for i in range(len(unique_patterns))]
    df = pd.DataFrame(False, index=data_dict.keys(), columns=columns)

    for name, pattern in pattern_dict.items():
        group_idx = unique_patterns.index(pattern)
        df.loc[name, f"group{group_idx+1}"] = True

    # 各グループの中身を格納
    group_elements = {}
    for i, pattern in enumerate(unique_patterns):
        true_vals = [v for v, present in zip(sorted(all_values), pattern) if present]

        if dim == "datetime" and true_vals:  # datetime 次元のときは開始・終了のみ
            group_elements[f"group{i+1}"] = {
                "start": min(true_vals),
                "end": max(true_vals),
            }
        else:
            group_elements[f"group{i+1}"] = true_vals if true_vals else []

    return df, group_elements

def convert_datetime(datetime_array, aux):
    """
    datetime配列から指定した補助座標を生成する

    Parameters
    ----------
    datetime_array : array-like
        日時配列
    aux : str
        生成する補助座標の種類
        "year", "month", "date", "time", "weekday"

    Returns
    -------
    array-like
        生成された補助座標配列
    """
    times = pd.to_datetime(datetime_array)
    if aux == "year":
        return times.strftime('%Y年')
    elif aux == "month":
        return str(int(times.month)) + '月'
    elif aux == "date":
        return times.strftime("%m/%d")
    elif aux == "time":
        return times.strftime("%H:%M")
    elif aux == "weekday":
        week_jp = {
            'Monday': '月',
            'Tuesday': '火',
            'Wednesday': '水',
            'Thursday': '木',
            'Friday': '金',
            'Saturday': '土',
            'Sunday': '日'
        }
        return times.day_name().map(week_jp)
    else:
        raise ValueError(f"Unknown aux: {aux}")

def apply_aux_coords_to_dataarray(plot_settings, merged_dataarray_dict, dict_aux_elements, map_dims_to_elements):
    """
    plot_settings に基づき、DataArray に補助座標を適用する。

    Parameters
    ----------
    plot_settings : list of dict
        YAMLなどで読み込んだプロット設定リスト
    merged_dataarray_dict : dict
        {data_name: xarray.DataArray} の辞書
    dict_aux_elements : dict
        {dim_name: pd.DataFrame} の辞書
    map_dims_to_elements : dict
        {aux_name: dim_name} の辞書

    Returns
    -------
    dict
        補助座標を追加した DataArray の辞書
    """
    for s in plot_settings:
        for plot in s["plots"]:
            name = plot["data_name"]
            da = merged_dataarray_dict[name]
            existing_coords = set(da.coords)

            # 補助座標候補を集める
            aux_candidates = []
            for key in ["graph", "subplot_row", "subplot_col", "series", "x"]:
                val = s.get(key)
                if val and val not in existing_coords:
                    aux_candidates.append(val)
            y_val = plot.get("y")
            if y_val and y_val not in existing_coords:
                aux_candidates.append(y_val)

            # 重複除去
            aux_candidates = list(set(aux_candidates))

            # map_dims_to_elements から key を取得して処理
            for aux in aux_candidates:
                aux_key = map_dims_to_elements.get(aux, None)
                if aux_key is None:
                    continue

                if aux_key == "datetime":
                    aux_data = convert_datetime(da.coords["datetime"].values, aux)
                    da = da.assign_coords({aux: (aux_key, aux_data)})
                else:
                    df = dict_aux_elements[aux_key]
                    if aux in df.columns:
                        da = da.assign_coords({aux: (aux_key, df[aux].values)})
            merged_dataarray_dict[name] = da

    return merged_dataarray_dict

def select_dim_and_value(label, key_prefix, options_dict):
    """dictのkey→valueを選択する二段階セレクトボックス"""
    selected_key = st.selectbox(
        f"{label}（大分類）",
        [""] + list(options_dict.keys()),
        key=f"{key_prefix}_key"
    )
    if selected_key:
        selected_value = st.selectbox(
            f"{label}（小分類）",
            [""] + options_dict[selected_key],
            key=f"{key_prefix}_val"
        )
    else:
        selected_value = ""
    return selected_value


# ---------------------------------------------------------------------
# 1) グラフ化対象データの読み込みと同一データを method 次元で結合
input_dir = "../input"  # ncファイル読み込み先フォルダ
# サブフォルダも含めて全ての.ncファイルを取得
nc_files = glob.glob(os.path.join(input_dir, "**", "*.nc"), recursive=True)
dataarray_list = []
label_map_data = {}
for nc_file in nc_files:
    da = xr.open_dataarray(nc_file)
    dataarray_list.append(da)
    label_map_data[da.name] = da.attrs.get("label_name", da.name)
print(f"読み込んだファイル数: {len(dataarray_list)}")
merged_dataarray_dict, missing_info = merge_dataarrays_by_name(dataarray_list)

# ---------------------------------------------------------------------
# 2) グラフ化対象データに補助座標を追加
# 設定フォルダ下の全ての.csvファイルを取得
settings_dir = "../settings"  # ncファイル読み込み先フォルダ
csv_files = glob.glob(os.path.join(settings_dir, "**", "*.csv"), recursive=True)

# 補助座標とその要素のdfを保持する辞書を作成
dict_aux_elements_jp = {}
for csv_file in csv_files:
    df = pd.read_csv(csv_file, encoding="cp932")
    dict_aux_elements_jp[df.columns[0]] = df

# 座標と日本語ラベルのマッピングを作成
map_dims_to_jp = {}
map_dims_to_elements_jp = {v: df.columns[0] for df in dict_aux_elements_jp.values() for v in df.columns}
map_dims_to_elements_jp.update({v: "datetime|日時" for v in ["datetime|日時", "year|年", "month|月", "date|日付", "time|時刻", "weekday|曜日"]})
for key in map_dims_to_elements_jp.keys():
    if "|" in key:
        left, right = key.split("|", 1)  # 最初の1回だけ分割
        map_dims_to_jp[left] = right if right else key  # 左側をキー、右側を値

# 座標要素と日本語ラベルのマッピングを作成
map_elements_to_jp = {}
for dict_key, df in dict_aux_elements_jp.items():
    # DataFrame の全セルをループ
    for col in df.columns:
        for val in df[col]:
            if pd.isna(val):
                continue
            if "|" in val:
                key, value = val.split("|", 1)  # 最初の1回だけ分割
            else:
                key, value = val, val

            # key がすでにある場合のチェック
            if key in map_elements_to_jp:
                if map_elements_to_jp[key] != value:
                    raise ValueError(f"キー '{key}' に異なる値が存在します: '{map_elements_to_jp[key]}' vs '{value}'")
                # 同じ value なら問題なし（何もしない）
            else:
                map_elements_to_jp[key] = value

# 補助座標とその要素のdfを保持する辞書から日本語を削除
dict_aux_elements = {}
for key, df in dict_aux_elements_jp.items():
    # dict のキーを "|" の左側だけに
    new_key = key.split("|")[0]
    # DataFrame の列名を "|" の左側だけに
    new_df = df.copy()
    new_df.columns = [col.split("|")[0] for col in new_df.columns]
    # DataFrame の中身のセルを "|" の左側だけに
    new_df = new_df.applymap(lambda x: str(x).split("|")[0] if pd.notna(x) else x)
    dict_aux_elements[new_key] = new_df

# 補助座標と主要座標のマッピングを作成
map_dims_to_elements = {}
for k, v in map_dims_to_elements_jp.items():
    new_key = k.split("|", 1)[0]  # '|' が無ければそのまま
    new_value = v.split("|", 1)[0]  # '|' が無ければそのまま
    map_dims_to_elements[new_key] = new_value

dict_dims_aux = {}
for k, v in map_dims_to_elements.items():
    dict_dims_aux.setdefault(v, []).append(k)

# ===== ページ切り替え =====
page = st.sidebar.radio("ページ選択", ["データ確認", "YAML生成", "グラフ生成"])

if page == "データ確認":
    # 表示
    st.title("DataArrayビューア")

    # データ概要
    st.header("📊 データ概要")
    df_summary = summarize_dataarrays(merged_dataarray_dict)
    st.dataframe(df_summary, use_container_width=True)

    # データ間要素パターン確認
    st.title("データ間要素パターン確認")
    for dim in ["categoryA", "method", "datetime"]:
        st.header(f"次元: {dim}")
        df_dim, groups = make_dim_presence_table(merged_dataarray_dict, dim)

        st.write("各データのグループ（True=該当データ）")
        st.dataframe(df_dim, use_container_width=True)

        st.write("各グループの要素内容")
        for g, members in groups.items():
            with st.expander(f"{g} の要素一覧"):
                if dim == "datetime" and isinstance(members, dict):
                    st.write(f"開始: {members['start']}")
                    st.write(f"終了: {members['end']}")
                elif members:
                    st.write(", ".join(map(str, members)))
                else:
                    st.write("（なし）")

elif page == "YAML生成":
    st.title("📑 YAML設定ファイル生成")

    yaml_config = []
    num_configs = st.number_input("設定セット数", min_value=1, value=1, step=1)

    for i in range(num_configs):
        st.header(f"設定セット {i+1}")

        output_name = st.text_input(f"[{i+1}] 出力フォルダ名", "", key=f"output_{i}")

        graph = select_dim_and_value(f"[{i+1}] グラフ軸に使う次元", f"graph_{i}", dict_dims_aux)
        subplot_row = select_dim_and_value(f"[{i+1}] subplot 行方向", f"subplot_row_{i}", dict_dims_aux)
        subplot_col = select_dim_and_value(f"[{i+1}] subplot 列方向", f"subplot_col_{i}", dict_dims_aux)
        series = select_dim_and_value(f"[{i+1}] 系列を分ける次元", f"series_{i}", dict_dims_aux)

        # plots 部分
        st.subheader(f"[{i+1}] プロット設定")
        num_plots = st.number_input(f"[{i+1}] プロット数", min_value=1, value=1, step=1, key=f"plots_{i}")

        plots = []
        for j in range(num_plots):
            with st.expander(f"[{i+1}] プロット {j+1}"):
                graph_type = st.selectbox(
                    f"グラフ種類 (プロット {j+1})",
                    ["", "line", "bar", "histogram", "heatmap"],
                    index=0,
                    key=f"graph_type_{i}_{j}"
                )
                data_name = st.text_input(f"データ名 (プロット {j+1})", "", key=f"data_name_{i}_{j}")
                y = select_dim_and_value(f"Y座標 (プロット {j+1})", f"y_{i}_{j}", dict_dims_aux)
                y_axis = st.selectbox(f"Y軸 (プロット {j+1})", ["", 1, 2], index=0, key=f"y_axis_{i}_{j}")
                plot_series = select_dim_and_value(f"series (プロット {j+1})", f"plot_series_{i}_{j}", dict_dims_aux)

                plot_entry = {
                    "graph_type": graph_type if graph_type else None,
                    "data_name": data_name if data_name else None,
                    "y": y if y else None,
                    "y_axis": int(y_axis) if y_axis in [1, 2] else None,
                    "series": plot_series if plot_series else None,
                }
                plot_entry = {k: v for k, v in plot_entry.items() if v is not None}
                plots.append(plot_entry)

        # histogram の場合は x を空にする
        if any(p.get("graph_type") == "histogram" for p in plots):
            x_axis = None
        else:
            x_axis = select_dim_and_value(f"[{i+1}] X軸", f"x_{i}", dict_dims_aux)

        config_entry = {
            "output_name": output_name if output_name else None,
            "graph": graph if graph else None,
            "subplot_row": subplot_row if subplot_row else None,
            "subplot_col": subplot_col if subplot_col else None,
            "series": series if series else None,
            "x": x_axis if x_axis else None,
            "plots": plots,
        }
        config_entry = {k: v for k, v in config_entry.items() if v is not None}
        yaml_config.append(config_entry)

    # YAML表示
    st.subheader("生成されたYAML")
    st.code(yaml.dump(yaml_config, allow_unicode=True), language="yaml")

    # YAML文字列に変換
    yaml_str = yaml.dump(yaml_config, allow_unicode=True)

    # ダウンロードボタン
    st.download_button(
        label="YAMLファイルをダウンロード",
        data=yaml_str,
        file_name="plot_setting.yaml",
        mime="text/yaml",
    )

elif page == "グラフ生成":
    st.title("📑 グラフ生成")
    uploaded_file = st.file_uploader("YAMLファイルを選択してください", type=["yaml", "yml"])

    if uploaded_file is not None:
        # 2. YAML内容を表示
        try:
            plot_settings = yaml.safe_load(uploaded_file)
            st.json(plot_settings)  # 見やすく表示
        except Exception as e:
            st.error(f"YAML読み込みエラー: {e}")

        yaml_general_plot_setting = """\
        font.family: "MS Gothic"      # フォント名 (指定しない場合はMeiryo) "MS Gothic"
        font.size: 10                 # 全体のデフォルトサイズ
        axes.titlesize: 12            # 図タイトル
        axes.labelsize: 10            # 軸ラベル
        xtick.labelsize: 8            # x軸目盛
        ytick.labelsize: 8            # y軸目盛
        legend.fontsize: 9            # 凡例
        """
        st.subheader("一般設定 YAML（編集可能）")
        edited_general_yaml = st.text_area("編集可能な一般設定 YAML", value=yaml_general_plot_setting, height=200)
        try:
            general_plot_setting = yaml.safe_load(edited_general_yaml)
        except Exception as e:
            st.error(f"一般設定 YAML 読み込みエラー: {e}")
            general_plot_setting = {}
        plt.rcParams.update(general_plot_setting)
        
        # 3. ボタン押下で処理
        if st.button("処理を実行"):
            for plot_setting in plot_settings:
                output_path = os.path.join("../output", plot_setting["output_name"])
                os.makedirs(output_path, exist_ok=True)
                figs=[]
                output_paths_fig = []
                for i, plot in enumerate(plot_setting["plots"]):
                    data = merged_dataarray_dict[plot["data_name"]]
                    graph_aux = plot_setting["graph"]
                    if graph_aux is not None:
                        graph_aux_elements = sorted(list(set(data.coords[graph_aux].values)))
                    else:
                        graph_aux_elements = [None]
                    for fig_idx, graph_aux_element in enumerate(graph_aux_elements):
                        if graph_aux_element is not None:
                            graph_dim = map_dims_to_elements[graph_aux]
                            data_graph = data.sel({graph_dim: data.coords[graph_aux] == graph_aux_element})
                        else:
                            data_graph = data
                        subplot_row_aux = plot_setting["subplot_row"]
                        if subplot_row_aux is not None:
                            subplot_row_aux_elements = sorted(list(set(data_graph.coords[subplot_row_aux].values)))
                        else:
                            subplot_row_aux_elements = [None]
                        subplot_col_aux = plot_setting["subplot_col"]
                        if subplot_col_aux is not None:
                            subplot_col_aux_elements = sorted(list(set(data_graph.coords[subplot_col_aux].values)))
                        else:
                            subplot_col_aux_elements = [None]
                        if i == 0:
                            fig, axes = plt.subplots(len(subplot_row_aux_elements), len(subplot_col_aux_elements), figsize=(6,6), sharex=True, sharey=True)
                            output_path_fig = os.path.join(output_path, graph_aux_element) if graph_aux_element is not None else os.path.join(output_path, "graph")
                        else:
                            fig = figs[fig_idx]
                            axes = fig.axes

                        if i == 0:
                            # flattenして常に1次元のarrayに変換
                            if isinstance(axes, np.ndarray):
                                axes = axes.ravel()
                            else:
                                axes = np.array([axes])  # 単一の場合は長さ1の配列にする

                        nrows = len(subplot_row_aux_elements)
                        ncols = len(subplot_col_aux_elements)
                        for idx, (subplot_row_aux_element, subplot_col_aux_element) in enumerate(itertools.product(subplot_row_aux_elements, subplot_col_aux_elements),1):
                            ax = axes[idx - 1]
                            # y_axis=2 の場合だけ twinx
                            ax2 = ax.twinx() if plot["y_axis"] == 2 else None
                            if subplot_col_aux_element is not None:
                                subplot_col_dim = map_dims_to_elements[subplot_col_aux]
                                data_subplot = data_graph.sel({subplot_col_dim: data_graph.coords[subplot_col_aux] == subplot_col_aux_element})
                            else:
                                data_subplot = data_graph
                            if subplot_row_aux_element is not None:
                                subplot_row_dim = map_dims_to_elements[subplot_row_aux]
                                data_subplot = data_subplot.sel({subplot_row_dim: data_graph.coords[subplot_row_aux] == subplot_row_aux_element})
                            else:
                                data_subplot = data_subplot
                            series_aux = plot.get("series", plot_setting["series"])
                            if series_aux is not None:
                                series_aux_elements = sorted(list(set(data_subplot.coords[series_aux].values)))
                            else:
                                series_aux_elements = [None]

                            # subplot の行・列インデックスを計算
                            row_idx = (idx - 1) // ncols   # 0-based 行番号
                            col_idx = (idx - 1) % ncols    # 0-based 列番号

                            # --- 軸ラベル付け ---
                            # TODO: 今は軸の左側、下側に区分を書いているが、図のタイトルに区分を入れる方法もある
                            if (col_idx == 0) & (not ax.get_ylabel()):  # 一番左の列
                                label = map_elements_to_jp.get(subplot_row_aux_element, subplot_row_aux_element) if subplot_row_aux_element is not None else None
                                data_name = label_map_data.get(plot["data_name"], plot["data_name"])
                                label_data_name = label+"\n"+data_name if label is not None else data_name
                                ax.set_ylabel(label_data_name)
                            if (col_idx == ncols - 1) & (ax2 is not None):  # 一番右の列、かつ ax2 がある
                                if not ax2.get_ylabel():  # ylabel が空文字なら実行
                                    data_name = label_map_data.get(plot["data_name"], plot["data_name"])
                                    ax2.set_ylabel(data_name)
                            if row_idx == nrows - 1:  # 一番下の行
                                label = map_elements_to_jp.get(subplot_col_aux_element, subplot_col_aux_element) if subplot_col_aux_element is not None else None
                                x_name = map_dims_to_jp.get(plot_setting["x"], plot_setting["x"])
                                label_x_name = x_name+"\n"+label if label is not None else x_name
                                ax.set_xlabel(label_x_name)

                            for series_idx, series_aux_element in enumerate(series_aux_elements,1):
                                if series_aux_element is not None:
                                    series_dim = map_dims_to_elements[series_aux]
                                    data_series = data_subplot.sel({series_dim: data_subplot.coords[series_aux] == series_aux_element})
                                else:
                                    data_series = data_subplot
                                target_ax = ax2 if plot["y_axis"]==2 else ax
                                # TODO: seriesが無い場合は凡例が出ないが、他データでのseriesがある場合はデータ名として凡例を出したい
                                # label_name = map_elements_to_jp.get(series_aux_element, series_aux_element) if series_aux_element is not None else None
                                if series_aux_element is not None:
                                    label_name = map_elements_to_jp.get(series_aux_element, series_aux_element)
                                else:
                                    label_name = label_map_data.get(plot["data_name"], plot["data_name"])
                                draw_graph(data_series, plot_setting, target_ax, plot, series_idx, len(series_aux_elements), label_name)

                                if (i==0) & (row_idx == nrows - 1) & (series_idx==1) & (plot_setting["x"]=="datetime"):
                                    locator = mdates.AutoDateLocator()
                                    formatter = CustomConciseDateFormatter(locator)
                                    ax.xaxis.set_major_locator(locator)
                                    ax.xaxis.set_major_formatter(formatter)
                                    # plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
                                    # rng = np.unique(data_series.coords[plot_setting["x"]].values)
                                    # add_multi_level_xticks(target_ax, rng)
                                    # fig.subplots_adjust(bottom=0.25)  # 下の余白を25%くらい確保
                                    print()

                        if i == 0:
                            figs.append(fig)
                            output_paths_fig.append(output_path_fig)

                for fig, output_path_fig in zip(figs, output_paths_fig):
                    # --- handles, labelsを全axから収集 ---
                    handles, labels = [], []
                    for ax in fig.axes:
                        h, l = ax.get_legend_handles_labels()
                        handles.extend(h)
                        labels.extend(l)
                    # --- 重複を削除 ---
                    by_label_type = {}
                    for handle, label in zip(handles, labels):
                        key = (label, type(handle))  # タプルでユニークキーを作る
                        by_label_type[key] = handle
                    # --- figにまとめて凡例を置く ---
                    fig.legend(by_label_type.values(),
                            [k[0] for k in by_label_type.keys()],
                            loc="upper center",
                            ncol=len(by_label_type),
                            bbox_to_anchor=(0.5, 1.0))

                    plt.tight_layout()
                    fig.savefig(f"{output_path_fig}.png")    # PNG形式で保存
                    plt.close(fig)           # メモリ解放
            st.success("処理が完了しました！")