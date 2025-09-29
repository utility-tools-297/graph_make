# import matplotlib.pyplot as plt
# import matplotlib.dates as mdates
# import pandas as pd

# # ダミーデータ
# dates = pd.date_range("2024-12-28", periods=72, freq="H")  # 3日間の時間ごと
# values = range(len(dates))

# fig, ax = plt.subplots(figsize=(12,4))
# ax.plot(dates, values)

# # 軸を時間ごとに細かく打つ
# ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))  # 6時間ごと
# ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))    # 1段目: 時間

# # --- カスタムで複数段ラベルを作る ---
# labels_time = [d.strftime("%H") for d in dates]
# labels_day  = [d.strftime("%d") if (i==0 or d.day != dates[i-1].day) else "" for i,d in enumerate(dates)]
# labels_month= [d.strftime("%b") if (i==0 or d.month!=dates[i-1].month) else "" for i,d in enumerate(dates)]
# labels_year = [d.strftime("%Y") if (i==0 or d.year != dates[i-1].year) else "" for i,d in enumerate(dates)]

# # まとめてラベルを作成（4段）
# labels = [f"{y}\n{m}\n{d}\n{h}" for y,m,d,h in zip(labels_year, labels_month, labels_day, labels_time)]

# ax.set_xticks(dates[::6])   # 6時間ごとに tick を置く
# ax.set_xticklabels(labels[::6])

# plt.tight_layout()
# plt.show()

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from CustomConciseDateFormatter import CustomConciseDateFormatter
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
mpl.rcParams['font.family'] = 'MS Gothic'     # Windows

# ==== データ生成 ====
date_rng = pd.date_range("2019-12-30", periods=532800, freq="1min")
y = np.sin(np.linspace(0, 200*np.pi, len(date_rng)))

# ==== 確認用レンジ ====
ranges = [
    ("数年スパン", slice(0, 532800, 5000)),   # 年表示確認
    ("数か月スパン", slice(0, 50400, 200)),   # 月表示確認
    ("数日スパン", slice(0, 5760, 50)),       # 日表示確認
    ("数時間スパン", slice(0, 1560, 5)),       # 時間表示確認
    ("分・秒スパン", slice(0, 200, 1)),       # 分・秒表示確認
]

# ==== グラフ描画 ====
fig, axes = plt.subplots(len(ranges), 1, figsize=(10, 12))

for ax, (title, slc) in zip(axes, ranges):
    x = date_rng[slc]
    ax.plot(x, y[slc])

    locator = mdates.AutoDateLocator()
    formatter = CustomConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_locator(MaxNLocator(5))

    # 範囲の開始と終了をタイトルに追加
    start, end = x[0], x[-1]
    ax.set_title(f"{title}: {start} → {end}")

fig.subplots_adjust(hspace=1.5)   # デフォルトは 0.2 くらい
plt.tight_layout()
plt.show()