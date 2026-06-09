#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 16:00:50 2026

@author: gezhy
"""

"""
工具函数模块
"""

import os
import logging
import pickle
import json
from datetime import datetime
from typing import Any, Optional
import numpy as np


def setup_logger(name: str, level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """设置日志记录器
    
    Args:
        name: 日志记录器名称
        log_file: 日志文件路径（可选）
        level: 日志级别
    
    Returns:
        配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # 清除已有的处理器
    logger.handlers.clear()
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器（可选）
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def ensure_dir(path: str) -> str:
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def save_pickle(obj: Any, filepath: str) -> None:
    """保存对象为pickle文件"""
    ensure_dir(os.path.dirname(filepath) if os.path.dirname(filepath) else '.')
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    print(f"✅ 已保存: {filepath}")


def load_pickle(filepath: str) -> Any:
    """加载pickle文件"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_json(obj: Any, filepath: str) -> None:
    """保存对象为JSON文件"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def load_json(filepath: str) -> Any:
    """加载JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_timestamp() -> str:
    """获取时间戳字符串"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_memory_size(size_bytes: int) -> str:
    """格式化内存大小"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def estimate_memory_usage(n_nodes: int, n_edges: int, n_features: int) -> dict:
    """估算内存使用"""
    # 邻接矩阵（稀疏）
    adj_memory = n_edges * 16  # 每条边约16字节
    # 特征矩阵
    feature_memory = n_edges * n_features * 8  # float64
    # 总计
    total = adj_memory + feature_memory
    
    return {
        'adjacency_matrix': format_memory_size(adj_memory),
        'feature_matrix': format_memory_size(feature_memory),
        'total_estimated': format_memory_size(total)
    }


class ProgressTracker:
    """进度跟踪器（不依赖tqdm时的备选方案）"""
    
    def __init__(self, total: int, desc: str = "", print_every: int = 10):
        self.total = total
        self.desc = desc
        self.print_every = print_every
        self.current = 0
        self.start_time = datetime.now()
    
    def update(self, n: int = 1) -> None:
        self.current += n
        progress = (self.current / self.total) * 100
        if self.current % self.print_every == 0 or self.current == self.total:
            elapsed = (datetime.now() - self.start_time).total_seconds()
            eta = (elapsed / self.current) * (self.total - self.current) if self.current > 0 else 0
            print(f"\r{self.desc}: {progress:.1f}% ({self.current}/{self.total}) "
                  f"- Elapsed: {elapsed:.1f}s - ETA: {eta:.1f}s", end="")
            if self.current == self.total:
                print()
    
    def close(self) -> None:
        pass


def get_year_range(start_year: int, end_year: int) -> list:
    """
    获取年份范围列表
    
    Args:
        start_year: 起始年份
        end_year: 结束年份
    
    Returns:
        年份列表
    """
    return list(range(start_year, end_year + 1))


def format_time_elapsed(seconds: float) -> str:
    """
    格式化耗时显示
    
    Args:
        seconds: 秒数
    
    Returns:
        格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.2f}秒"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}分钟"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}小时"


# 扁平化处理json
def flatten_json(data, parent_key='', sep='_'):
    """递归扁平化JSON对象"""
    items = []
    if isinstance(data, dict):
        for k, v in data.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            items.extend(flatten_json(v, new_key, sep).items())
    elif isinstance(data, list):
        for i, v in enumerate(data):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            items.extend(flatten_json(v, new_key, sep).items())
    else:
        items.append((parent_key, data))
    return dict(items)

