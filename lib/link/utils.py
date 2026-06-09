#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数：日志配置、随机种子、内存监控等。
"""
from __future__ import annotations

import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np


# ------------------------------------------------------------------ #
#  日志配置
# ------------------------------------------------------------------ #
def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    fmt: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt: str = "%Y-%m-%d %H:%M:%S",
):
    """配置全局日志。

    Parameters
    ----------
    level    : 日志级别，默认 INFO
    log_file : 若指定，则同时写入文件
    """
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers, force=True)


# ------------------------------------------------------------------ #
#  随机种子
# ------------------------------------------------------------------ #
def set_seed(seed: int = 42):
    """固定随机种子，确保实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
    logging.getLogger(__name__).info("随机种子已设置：%d", seed)


# ------------------------------------------------------------------ #
#  内存监控
# ------------------------------------------------------------------ #
def get_memory_usage_mb() -> float:
    """返回当前进程内存占用（MB）。"""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        return -1.0


def log_memory(tag: str = ""):
    """记录当前内存使用。"""
    mb = get_memory_usage_mb()
    if mb >= 0:
        logging.getLogger(__name__).info("内存使用 [%s]: %.1f MB", tag, mb)


# ------------------------------------------------------------------ #
#  计时上下文管理器
# ------------------------------------------------------------------ #
@contextmanager
def timer(name: str = "", logger: Optional[logging.Logger] = None):
    """计时上下文管理器。

    Examples
    --------
    >>> with timer("特征提取"):
    ...     X = extract_features(pairs)
    """
    _logger = logger or logging.getLogger(__name__)
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        _logger.info("⏱  %s 耗时：%.2f 秒", name, elapsed)


# ------------------------------------------------------------------ #
#  特征重要性可视化
# ------------------------------------------------------------------ #
def plot_feature_importance(
    feature_names,
    importances,
    top_n: int = 20,
    save_path: Optional[str] = None,
):
    """绘制特征重要性条形图。"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
    except ImportError:
        print("matplotlib 未安装，跳过绘图。")
        return

    indices = np.argsort(importances)[::-1][:top_n]
    names = [feature_names[i] for i in indices]
    values = importances[indices]

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    ax.barh(range(len(names)), values[::-1], align="center")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top-{top_n} 特征重要性")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logging.getLogger(__name__).info("特征重要性图已保存：%s", save_path)
    plt.show()


# ------------------------------------------------------------------ #
#  结果目录管理
# ------------------------------------------------------------------ #
def make_output_dir(base_dir: str, experiment_name: str) -> str:
    """创建带时间戳的实验输出目录。"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    logging.getLogger(__name__).info("实验输出目录：%s", out_dir)
    return out_dir
