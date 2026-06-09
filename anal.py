#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 17 08:24:40 2026
@author: gezhy

"""

import os
os.chdir("/media/study/code/python/coauth/")

import json
import numpy as np
import pandas as pd
import networkx as nx

from scipy import stats
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

from lib.plot.line_plotter import LinePlotter

from lib.ge_utils.utils import save_json, load_json

##======================================
# 可视化最终结果
##======================================

data = load_json('./output/result_with_text-0417.json')

# 提取各年份的均值和标准差
years = [d['test_year'] for d in data]
metrics = ['auc', 'ap', 'f1', 'precision', 'recall', 'accuracy', 'mcc']

means_df = pd.DataFrame([d['mean'] for d in data], index=years)
stds_df = pd.DataFrame([d['std'] for d in data], index=years)
dataset_num = 7

print("=" * 80)
print("各测试年份性能指标汇总 (Mean ± Std)")
print("=" * 80)
for metric in metrics:
    print(f"\n{metric.upper()}:")
    for year in years:
        mean_val = means_df.loc[year, metric]
        std_val = stds_df.loc[year, metric]
        print(f"  {year}: {mean_val:.4f} ± {std_val:.4f}")


# 提取各数据集的完整 metrics_list（只有前4个数据集有完整数据）
datasets_with_full_data = []
for d in data:
    if len(d['metrics_list']) > 0:
        datasets_with_full_data.append(d)

print(f"有完整样本数据的数据集数量: {len(datasets_with_full_data)}")
for d in datasets_with_full_data:
    print(f"  - test_year={d['test_year']}, samples={len(d['metrics_list'])}")

# 提取各数据集的AUC样本
auc_samples = {}
for d in datasets_with_full_data:
    year = d['test_year']
    auc_samples[year] = [m['auc'] for m in d['metrics_list']]

# ============================================================
# 1. Friedman检验（非参数检验，跨年份整体差异）
# ============================================================
print("\n" + "=" * 70)
print("1. Friedman 检验（检验各年份AUC整体是否存在显著差异）")
print("=" * 70)

# 对有完整数据的4个年份做Friedman检验
years_full = [d['test_year'] for d in datasets_with_full_data]
auc_matrix = np.array([auc_samples[y] for y in years_full])  # shape: (4, 30)

stat, p_value = stats.friedmanchisquare(*auc_matrix)
print(f"Friedman statistic: {stat:.4f}")
print(f"p-value: {p_value:.6f}")
print(f"结论: {'存在显著差异 (p < 0.05)' if p_value < 0.05 else '无显著差异'}")

# ============================================================
# 2. 相邻年份 Wilcoxon 符号秩检验（配对）
# ============================================================
print("\n" + "=" * 70)
print("2. 相邻年份 Wilcoxon 符号秩检验（AUC，配对样本）")
print("=" * 70)

year_pairs = [(years_full[i], years_full[i+1]) for i in range(len(years_full)-1)]
for y1, y2 in year_pairs:
    stat, p = stats.wilcoxon(auc_samples[y1], auc_samples[y2])
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"  {y1} vs {y2}: W={stat:.1f}, p={p:.6f} {sig}")

# ============================================================
# 3. 所有年份两两 Wilcoxon 检验（AUC）+ Bonferroni校正
# ============================================================
print("\n" + "=" * 70)
print("3. 所有年份两两 Wilcoxon 检验（AUC）+ Bonferroni 校正")
print("=" * 70)

pairs = list(combinations(years_full, 2))
n_tests = len(pairs)
alpha = 0.05
alpha_corrected = alpha / n_tests

results_pairwise = []
for y1, y2 in pairs:
    stat, p = stats.wilcoxon(auc_samples[y1], auc_samples[y2])
    results_pairwise.append((y1, y2, stat, p))

print(f"Bonferroni校正后显著性阈值: α = {alpha}/{n_tests} = {alpha_corrected:.4f}")
print(f"\n{'Year1':>6} {'Year2':>6} {'W-stat':>10} {'p-value':>12} {'Bonf-Sig':>10} {'Effect(r)':>10}")
print("-" * 65)
for y1, y2, stat, p in results_pairwise:
    n = len(auc_samples[y1])
    # 效应量 r = Z / sqrt(N)
    z = stats.norm.ppf(1 - p/2)
    r = z / np.sqrt(n)
    sig_bonf = "***" if p < alpha_corrected/10 else ("**" if p < alpha_corrected else ("*" if p < alpha else "ns"))
    print(f"  {y1:>4} {y2:>4} {stat:>12.1f} {p:>12.6f} {sig_bonf:>10} {r:>10.4f}")


# ============================================================
# 4. 对所有指标做跨年份趋势分析（基于均值）
# ============================================================
print("=" * 70)
print("4. 各指标 Spearman 趋势相关性检验（年份 vs 均值）")
print("=" * 70)

years_all = np.array(years)
for metric in metrics:
    vals = means_df[metric].values
    rho, p = stats.spearmanr(years_all, vals)
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"  {metric.upper():>12}: ρ = {rho:+.4f}, p = {p:.4f} {sig}")

# ============================================================
# 5. 各指标完整数据集的 Kruskal-Wallis 检验
# ============================================================
print("\n" + "=" * 70)
print(f"5. Kruskal-Wallis 检验（各指标跨年份差异，{dataset_num}个完整数据集）")
print("=" * 70)

for metric in metrics:
    samples_by_year = []
    for d in datasets_with_full_data:
        samples_by_year.append([m[metric] for m in d['metrics_list']])
    stat, p = stats.kruskal(*samples_by_year)
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"  {metric.upper():>12}: H = {stat:.4f}, p = {p:.6f} {sig}")

# ============================================================
# 6. 计算各指标的 Cohen's d（2019 vs 2022，最大跨度）
# ============================================================
print("\n" + "=" * 70)
print("6. Cohen's d 效应量（2019 vs 2025，最大跨度对比）")
print("=" * 70)

def cohens_d(x, y):
    n_x, ny = len(x), len(y)
    pooled_std = np.sqrt(((n_x-1)*np.std(x, ddof=1)**2 + (ny-1)*np.std(y, ddof=1)**2) / (n_x+ny-2))
    return (np.mean(y) - np.mean(x)) / pooled_std

d_2019 = datasets_with_full_data[0]  # 2019
d_2022 = datasets_with_full_data[3]  # 2022
d_2025 = datasets_with_full_data[6]  # 2025

for metric in metrics:
    x = [m[metric] for m in d_2019['metrics_list']]
    y = [m[metric] for m in d_2025['metrics_list']]
    d = cohens_d(x, y)
    level = "large" if abs(d) >= 0.8 else ("medium" if abs(d) >= 0.5 else "small")
    print(f"  {metric.upper():>12}: d = {d:+.4f} ({level})")

# ============================================================
# 7. 可视化
# ============================================================

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


years_all = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
metrics_plot = ['auc', 'ap', 'f1', 'recall', 'accuracy', 'mcc']
metric_labels = ['AUC', 'AP', 'F1-Score', 'Recall', 'Accuracy', 'MCC']
colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']

means_data = {m: [means_df.loc[y, m] for y in years_all] for m in metrics_plot}
stds_data  = {m: [stds_df.loc[y, m] for y in years_all] for m in metrics_plot}

fig = plt.figure(figsize=(18, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# --- 子图1：主要指标趋势折线图 ---
ax_main = fig.add_subplot(gs[0, :2])
for i, (metric, label, color) in enumerate(zip(metrics_plot, metric_labels, colors)):
    vals = means_data[metric]
    errs = stds_data[metric]
    ax_main.plot(years_all, vals, 'o-', color=color, linewidth=2, markersize=6, label=label)
    ax_main.fill_between(years_all,
                         [v - e for v, e in zip(vals, errs)],
                         [v + e for v, e in zip(vals, errs)],
                         alpha=0.12, color=color)

idx = 0
lines = ax_main.get_lines()
for line in lines:
    x = line.get_xdata()[idx]
    y = line.get_ydata()[idx]
    #print(f"{x} {y}")
    idx = idx + 1
    ax_main.text(x, y, line.get_label())

ax_main.set_xlabel('Test Year', fontsize=12)
ax_main.set_ylabel('Score', fontsize=12)
ax_main.set_title('Performance Metrics Trend over Test Years (Mean ± Std)', fontsize=13, fontweight='bold')
ax_main.set_xticks(years_all)
ax_main.set_ylim(0.45, 1.0)
ax_main.legend(loc='lower right', fontsize=9, ncol=3)
ax_main.grid(True, alpha=0.3, linestyle='--')
ax_main.axvline(x=2021.5, color='gray', linestyle=':', alpha=0.5)

# --- 子图2：Precision 单独展示（趋势不显著）---
ax_prec = fig.add_subplot(gs[0, 2])
prec_vals = [means_df.loc[y, 'precision'] for y in years_all]
prec_stds = [stds_df.loc[y, 'precision'] for y in years_all]
ax_prec.errorbar(years_all, prec_vals, yerr=prec_stds, fmt='s-', color='#795548',
                 linewidth=2, markersize=6, capsize=4, elinewidth=1.5)
ax_prec.set_xlabel('Test Year', fontsize=11)
ax_prec.set_ylabel('Precision', fontsize=11)
ax_prec.set_title('Precision Trend\n(ρ = -0.43, ns)', fontsize=11, fontweight='bold')
ax_prec.set_xticks(years_all)
ax_prec.set_xticklabels(years_all, rotation=45, fontsize=8)
ax_prec.set_ylim(0.84, 0.94)
ax_prec.grid(True, alpha=0.3, linestyle='--')

# --- 子图3：AUC 箱线图（4个完整数据集）---
ax_box = fig.add_subplot(gs[1, :2])
years_full_list = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
auc_box_data = [auc_samples[y] for y in years_full_list]
bp = ax_box.boxplot(auc_box_data, positions=range(len(years_full_list)),
                    patch_artist=True, widths=0.5,
                    medianprops=dict(color='red', linewidth=2))
box_colors = ['#BBDEFB', '#C8E6C9', '#FFE0B2', '#F8BBD9']
for patch, color in zip(bp['boxes'], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

# 添加均值点
for i, y in enumerate(years_full_list):
    ax_box.scatter(i, np.mean(auc_samples[y]), marker='D', color='navy', s=50, zorder=5)

ax_box.set_xticks(range(len(years_full_list)))
ax_box.set_xticklabels([str(y) for y in years_full_list], fontsize=11)
ax_box.set_xlabel('Test Year', fontsize=12)
ax_box.set_ylabel('AUC', fontsize=12)
ax_box.set_title('AUC Distribution across Test Years (n=30 each)', fontsize=12, fontweight='bold')
ax_box.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加显著性标注
sig_pairs = [(0, 1, 'ns'), (1, 2, '***'), (2, 3, '***')]
y_max = max([max(d) for d in auc_box_data])
for idx, (i, j, sig) in enumerate(sig_pairs):
    y_pos = y_max + 0.005 + idx * 0.012
    ax_box.plot([i, i, j, j], [y_pos, y_pos+0.003, y_pos+0.003, y_pos], 'k-', linewidth=1)
    ax_box.text((i+j)/2, y_pos+0.004, sig, ha='center', va='bottom', fontsize=10,
                color='red' if sig != 'ns' else 'gray')

# --- 子图4：MCC 箱线图 ---
ax_mcc = fig.add_subplot(gs[1, 2])
mcc_box_data = [[m['mcc'] for m in d['metrics_list']] for d in datasets_with_full_data]
bp2 = ax_mcc.boxplot(mcc_box_data, positions=range(7), patch_artist=True, widths=0.5,
                     medianprops=dict(color='red', linewidth=2))
for patch, color in zip(bp2['boxes'], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
for i, d in enumerate(datasets_with_full_data):
    ax_mcc.scatter(i, np.mean([m['mcc'] for m in d['metrics_list']]),
                   marker='D', color='navy', s=40, zorder=5)
ax_mcc.set_xticks(range(7))
ax_mcc.set_xticklabels([str(y) for y in years_full_list], fontsize=9)
ax_mcc.set_xlabel('Test Year', fontsize=10)
ax_mcc.set_ylabel('MCC', fontsize=10)
ax_mcc.set_title('MCC Distribution', fontsize=11, fontweight='bold')
ax_mcc.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.savefig('./performance_analysis1.png', dpi=300, bbox_inches='tight')
plt.show()



'''
plt.suptitle('Co-authorship Network Link Prediction: Comprehensive Performance Analysis\n(Rolling Window Temporal Evaluation, 2019–2025)',
             fontsize=14, fontweight='bold', y=1.01)

================================================================
================================================================
'''

years_all = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
metrics_plot = ['auc', 'ap', 'f1', 'recall', 'accuracy', 'mcc']
metric_labels = ['AUC', 'AP', 'F1-Score', 'Recall', 'Accuracy', 'MCC']
colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']

means_data = {m: [means_df.loc[y, m] for y in years_all] for m in metrics_plot}
stds_data  = {m: [stds_df.loc[y, m] for y in years_all] for m in metrics_plot}

fig = plt.figure(figsize=(18, 14))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# --- 子图1：主要指标趋势折线图 ---
ax_main = fig.add_subplot(gs[0, :2])
for i, (metric, label, color) in enumerate(zip(metrics_plot, metric_labels, colors)):
    vals = means_data[metric]
    errs = stds_data[metric]
    ax_main.plot(years_all, vals, 'o-', color=color, linewidth=2, markersize=6, label=label)
    ax_main.fill_between(years_all,
                         [v - e for v, e in zip(vals, errs)],
                         [v + e for v, e in zip(vals, errs)],
                         alpha=0.12, color=color)

idx = 0
lines = ax_main.get_lines()
for line in lines:
    x = line.get_xdata()[idx]
    y = line.get_ydata()[idx]
    #print(f"{x} {y}")
    idx = idx + 1
    ax_main.text(x, y, line.get_label())

ax_main.set_xlabel('Test Year', fontsize=12)
ax_main.set_ylabel('Score', fontsize=12)
ax_main.set_title('Performance Metrics Trend over Test Years (Mean ± Std)', fontsize=13, fontweight='bold')
ax_main.set_xticks(years_all)
ax_main.set_ylim(0.45, 1.0)
ax_main.legend(loc='lower right', fontsize=9, ncol=3)
ax_main.grid(True, alpha=0.3, linestyle='--')
ax_main.axvline(x=2021.5, color='gray', linestyle=':', alpha=0.5)

# --- 子图2：Precision 单独展示（趋势不显著）---
ax_prec = fig.add_subplot(gs[0, 2])
prec_vals = [means_df.loc[y, 'precision'] for y in years_all]
prec_stds = [stds_df.loc[y, 'precision'] for y in years_all]
ax_prec.errorbar(years_all, prec_vals, yerr=prec_stds, fmt='s-', color='#795548',
                 linewidth=2, markersize=6, capsize=4, elinewidth=1.5)
ax_prec.set_xlabel('Test Year', fontsize=11)
ax_prec.set_ylabel('Precision', fontsize=11)
ax_prec.set_title('Precision Trend\n(ρ = -0.43, ns)', fontsize=11, fontweight='bold')
ax_prec.set_xticks(years_all)
ax_prec.set_xticklabels(years_all, rotation=45, fontsize=8)
ax_prec.set_ylim(0.84, 0.94)
ax_prec.grid(True, alpha=0.3, linestyle='--')

# --- 子图3：AUC 箱线图（4个完整数据集）---
ax_box = fig.add_subplot(gs[1, :2])
years_full_list = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
auc_box_data = [auc_samples[y] for y in years_full_list]
bp = ax_box.boxplot(auc_box_data, positions=range(len(years_full_list)),
                    patch_artist=True, widths=0.5,
                    medianprops=dict(color='red', linewidth=2))
box_colors = ['#BBDEFB', '#C8E6C9', '#FFE0B2', '#F8BBD9']
for patch, color in zip(bp['boxes'], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

# 添加均值点
for i, y in enumerate(years_full_list):
    ax_box.scatter(i, np.mean(auc_samples[y]), marker='D', color='navy', s=50, zorder=5)

ax_box.set_xticks(range(len(years_full_list)))
ax_box.set_xticklabels([str(y) for y in years_full_list], fontsize=11)
ax_box.set_xlabel('Test Year', fontsize=12)
ax_box.set_ylabel('AUC', fontsize=12)
ax_box.set_title('AUC Distribution across Test Years (n=30 each)', fontsize=12, fontweight='bold')
ax_box.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加显著性标注
sig_pairs = [(0, 1, 'ns'), (1, 2, '***'), (2, 3, '***')]
y_max = max([max(d) for d in auc_box_data])
for idx, (i, j, sig) in enumerate(sig_pairs):
    y_pos = y_max + 0.005 + idx * 0.012
    ax_box.plot([i, i, j, j], [y_pos, y_pos+0.003, y_pos+0.003, y_pos], 'k-', linewidth=1)
    ax_box.text((i+j)/2, y_pos+0.004, sig, ha='center', va='bottom', fontsize=10,
                color='red' if sig != 'ns' else 'gray')

# --- 子图4：MCC 箱线图 ---
ax_mcc = fig.add_subplot(gs[1, 2])
mcc_box_data = [[m['mcc'] for m in d['metrics_list']] for d in datasets_with_full_data]
bp2 = ax_mcc.boxplot(mcc_box_data, positions=range(7), patch_artist=True, widths=0.5,
                     medianprops=dict(color='red', linewidth=2))
for patch, color in zip(bp2['boxes'], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
for i, d in enumerate(datasets_with_full_data):
    ax_mcc.scatter(i, np.mean([m['mcc'] for m in d['metrics_list']]),
                   marker='D', color='navy', s=40, zorder=5)
ax_mcc.set_xticks(range(7))
ax_mcc.set_xticklabels([str(y) for y in years_full_list], fontsize=9)
ax_mcc.set_xlabel('Test Year', fontsize=10)
ax_mcc.set_ylabel('MCC', fontsize=10)
ax_mcc.set_title('MCC Distribution', fontsize=11, fontweight='bold')
ax_mcc.grid(True, alpha=0.3, linestyle='--', axis='y')

# --- 子图5：雷达图（各年份综合性能）---
ax_radar = fig.add_subplot(gs[2, :2], polar=True)
radar_metrics = ['AUC', 'AP', 'F1', 'Recall', 'Accuracy', 'MCC']
radar_keys = ['auc', 'ap', 'f1', 'recall', 'accuracy', 'mcc']
N = len(radar_metrics)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

radar_colors = ['#1565C0', '#2E7D32', '#E65100', '#AD1457', '#4A148C', '#006064', '#BF360C']
for i, year in enumerate(years_all):
    vals_r = [means_df.loc[year, k] for k in radar_keys]
    vals_r += vals_r[:1]
    ax_radar.plot(angles, vals_r, 'o-', linewidth=1.5, color=radar_colors[i], label=str(year), markersize=3)
    ax_radar.fill(angles, vals_r, alpha=0.05, color=radar_colors[i])

ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(radar_metrics, fontsize=11)
ax_radar.set_ylim(0.45, 1.0)
ax_radar.set_title('Radar Chart: Multi-metric Performance by Year', fontsize=12, fontweight='bold', pad=20)
ax_radar.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=9)
ax_radar.grid(True, alpha=0.3)

# --- 子图6：Spearman相关热力图 ---
ax_heat = fig.add_subplot(gs[2, 2])
spearman_rhos = []
spearman_ps = []
for metric in metrics:
    vals = means_df[metric].values
    rho, p = stats.spearmanr(years_all, vals)
    spearman_rhos.append(rho)
    spearman_ps.append(p)

bar_colors = ['#4CAF50' if p < 0.05 else '#FF9800' for p in spearman_ps]
bars = ax_heat.barh(metrics, spearman_rhos, color=bar_colors, edgecolor='white', height=0.6)
ax_heat.axvline(x=0, color='black', linewidth=0.8)
ax_heat.set_xlim(-1, 1.2)
ax_heat.set_xlabel("Spearman's ρ", fontsize=11)
ax_heat.set_title("Trend Correlation\n(Year vs Metric)", fontsize=11, fontweight='bold')
for i, (rho, p) in enumerate(zip(spearman_rhos, spearman_ps)):
    sig_str = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    ax_heat.text(rho + 0.03 if rho >= 0 else rho - 0.03, i,
                 f'{rho:.2f}{sig_str}', va='center', ha='left' if rho >= 0 else 'right', fontsize=9)
green_patch = mpatches.Patch(color='#4CAF50', label='p < 0.05')
orange_patch = mpatches.Patch(color='#FF9800', label='p ≥ 0.05')
ax_heat.legend(handles=[green_patch, orange_patch], fontsize=8, loc='lower right')
ax_heat.grid(True, alpha=0.3, axis='x', linestyle='--')

plt.suptitle('Co-authorship Network Link Prediction: Comprehensive Performance Analysis\n(Rolling Window Temporal Evaluation, 2019–2025)',
             fontsize=14, fontweight='bold', y=1.01)

plt.savefig('./performance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()






