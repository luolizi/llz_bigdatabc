import matplotlib.pyplot as plt
import pickle
import pandas as pd
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 1 加载所有保存的数据
# 原始股票数据表
with open(r"D:/works/llz_dsjbc/original_price.pkl", "rb") as f:
    df = pickle.load(f)
# 训练loss记录
with open(r"D:/works/llz_dsjbc/train_history.pkl", "rb") as f:
    history = pickle.load(f)
# 真实股价、预测股价
with open(r"D:/works/llz_dsjbc/predict_result.pkl", "rb") as f:
    y_real, y_pred = pickle.load(f)

df["Date"] = pd.to_datetime(df["Date"])

# ==========图1：1997-2020 整体股价走势==========
plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["Adj Close"], color="#ff6600", linewidth=1.2)
plt.title("亚马逊1997-2020复权收盘价走势")
plt.xlabel("日期")
plt.ylabel("复权收盘价")
plt.grid(alpha=0.3)
plt.savefig(r"D:/works/llz_dsjbc/1_股价总走势.png", dpi=300, bbox_inches="tight")
plt.show()

# ==========图2：年度平均成交量柱状图==========
year_vol = df.groupby(df["Date"].dt.year)["Volume"].mean()
plt.figure(figsize=(10, 5))
# 除以百万，单位百万股
plt.bar(year_vol.index, year_vol.values / 1000000, color="#3388dd")
plt.title("各年度平均成交量（百万股）")
plt.xlabel("年份")
plt.ylabel("平均成交量（百万股）")
plt.grid(axis="y", alpha=0.3)
plt.savefig(r"D:/works/llz_dsjbc/2_年度成交量.png", dpi=300, bbox_inches="tight")
plt.show()

# ==========图3 测试集真实值 vs 预测值对比==========
plt.figure(figsize=(11, 5))
plt.plot(y_real, label="真实股价", c="#22aa22")
plt.plot(y_pred, label="LSTM预测股价", c="#dd2222", linestyle="--")
plt.title("测试集真实值与预测对比")
plt.ylabel("股价")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(r"D:/works/llz_dsjbc/3_预测对比图.png", dpi=300, bbox_inches="tight")
plt.show()

# ==========图4 训练loss收敛曲线==========
plt.figure(figsize=(9, 4))
plt.plot(history["loss"], label="训练损失")
plt.plot(history["val_loss"], label="验证损失")
plt.title("模型Loss收敛曲线")
plt.xlabel("迭代轮次 Epoch")
plt.ylabel("MSE损失值")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(r"D:/works/llz_dsjbc/4_loss曲线.png", dpi=300, bbox_inches="tight")
plt.show()

print("四张可视化图片已全部保存至 D:/works/llz_dsjbc/")