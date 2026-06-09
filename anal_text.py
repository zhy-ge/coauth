#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 17 17:53:58 2026
@author: gezhy

"""

import os
os.chdir("/media/study/code/python/coauth/")

import json
import numpy as np
import pandas as pd
import networkx as nx

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from lib.ge_utils.utils import save_json, load_json

with_text = load_json('output/result_with_text-0417.json')
without_text = load_json('output/result_without_text-0417.json')


metrics = ["auc", "ap", "f1", "precision", "recall", "accuracy", "mcc"]
years = [2019, 2020, 2021, 2022, 2023, 2024, 2025]

print("=== Without Text (mean ± std) ===")
for d in without_text:
    print(f"\n{d['dataset_id']} (test_year={d['test_year']})")
    for m in metrics:
        print(f"  {m:12s}: {d['mean'][m]:.4f} ± {d['std'][m]:.4f}")

print("\n=== With Text (mean ± std) ===")
for d in with_text:
    print(f"\n{d['dataset_id']} (test_year={d['test_year']})")
    for m in metrics:
        print(f"  {m:12s}: {d['mean'][m]:.4f} ± {d['std'][m]:.4f}")


rows = []
for i, yr in enumerate(years):
    wo = without_text[i]
    wt = with_text[i]
    for m in metrics:
        rows.append({
            "Test Year": yr,
            "Metric": m.upper(),
            "Structural Only": f"{wo['mean'][m]:.4f}±{wo['std'][m]:.4f}",
            "Structural+Text": f"{wt['mean'][m]:.4f}±{wt['std'][m]:.4f}",
            "Δ (Text−Struct)": f"{wt['mean'][m]-wo['mean'][m]:+.4f}",
        })

df = pd.DataFrame(rows)
print(df.to_string(index=False))

# 计算各指标平均提升
print("\n=== 各指标跨年份平均 Δ ===")
for m in metrics:
    deltas = [with_text[i]["mean"][m] - without_text[i]["mean"][m] for i in range(4)]
    print(f"  {m.upper():12s}: avg Δ = {sum(deltas)/4:+.4f}  (per year: {[f'{d:+.4f}' for d in deltas]})")




metrics_to_plot = ["auc", "ap", "f1", "precision", "recall", "accuracy", "mcc"]
metric_labels   = ["AUC", "AP", "F1", "Precision", "Recall", "Accuracy", "MCC"]

# ── 颜色 / 样式 ───────────────────────────────────────────────────────
C_WO  = "#4C72B0"   # 无文本：蓝
C_WT  = "#DD8452"   # 有文本：橙
LS_WO = "-o"
LS_WT = "-s"


#fig, axes = plt.subplots(2, 4, figsize=(18, 9))
# 重排，为期刊排版
fig, axes = plt.subplots(4, 2, figsize=(9, 12))
axes = axes.flatten()

for idx, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
    ax = axes[idx]
    wo_means = [d["mean"][metric] for d in without_text]
    wo_stds  = [d["std"][metric]  for d in without_text]
    wt_means = [d["mean"][metric] for d in with_text]
    wt_stds  = [d["std"][metric]  for d in with_text]

    ax.errorbar(years, wo_means, yerr=wo_stds, fmt=LS_WO, color=C_WO,
                capsize=4, linewidth=2, markersize=7, label="Structural Only")
    ax.errorbar(years, wt_means, yerr=wt_stds, fmt=LS_WT, color=C_WT,
                capsize=4, linewidth=2, markersize=7, label="Structural + Text")

    # 差值标注
    for yr, wom, wtm in zip(years, wo_means, wt_means):
        diff = wtm - wom
        color = "#27ae60" if diff > 0 else "#e74c3c"
        ax.annotate(f"{diff:+.3f}", xy=(yr, max(wom, wtm)),
                    xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.5, color=color, fontweight="bold")

    ax.set_title(label, fontsize=13, fontweight="bold")
    ax.set_xticks(years)
    ax.set_xlabel("Test Year", fontsize=10)
    ax.set_ylabel("Score", fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)

    # y轴范围留白
    all_vals = wo_means + wt_means
    ymin = min(all_vals) - 0.05
    ymax = max(all_vals) + 0.06
    ax.set_ylim(ymin, ymax)

n_dataset = 7
# 第8个子图用于总结差异热力图
ax8 = axes[n_dataset]
diff_matrix = np.array([
    [with_text[i]["mean"][m] - without_text[i]["mean"][m]
     for m in metrics_to_plot]
    for i in range(n_dataset)
])

im = ax8.imshow(diff_matrix, cmap="RdYlGn", aspect="auto",
                vmin=-0.12, vmax=0.12)
ax8.set_xticks(range(len(metric_labels)))
ax8.set_xticklabels(metric_labels, rotation=30, ha="right", fontsize=9)
ax8.set_yticks(range(n_dataset))
ax8.set_yticklabels([f"Test {y}" for y in years], fontsize=9)
ax8.set_title("Δ (With Text − Without Text)", fontsize=11, fontweight="bold")

for i in range(n_dataset):
    for j in range(len(metric_labels)):
        val = diff_matrix[i, j]
        color = "black" if abs(val) < 0.08 else "white"
        ax8.text(j, i, f"{val:+.3f}", ha="center", va="center",
                 fontsize=8, color=color, fontweight="bold")

plt.colorbar(im, ax=ax8, fraction=0.046, pad=0.04)

plt.tight_layout()
#plt.savefig("output/comparison_plot.png", dpi=300, bbox_inches="tight")
plt.savefig("output/figure6.png", dpi=300, bbox_inches="tight")
plt.show()
print("图表已保存")

fig.suptitle("Link Prediction: Structural-Only vs. Structural+Text Features\n(Mean ± Std over 30 Samples)",
             fontsize=14, fontweight="bold", y=1.01)



