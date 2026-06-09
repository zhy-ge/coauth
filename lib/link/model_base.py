#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型基类与模型注册装饰器
"""
from __future__ import annotations
import abc
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  模型注册表
# ------------------------------------------------------------------ #
_MODEL_REGISTRY: Dict[str, type] = {}


def register_model(name: str):
    """装饰器：注册模型类。"""
    def decorator(cls):
        if name in _MODEL_REGISTRY:
            logger.warning("模型 '%s' 已注册，将被覆盖。", name)
        _MODEL_REGISTRY[name] = cls
        cls.model_name = name
        return cls
    return decorator


def get_model_class(name: str) -> type:
    if name not in _MODEL_REGISTRY:
        raise KeyError(f"未找到模型 '{name}'，已注册：{list(_MODEL_REGISTRY.keys())}")
    return _MODEL_REGISTRY[name]


def list_models() -> List[str]:
    return list(_MODEL_REGISTRY.keys())


# ------------------------------------------------------------------ #
#  模型基类
# ------------------------------------------------------------------ #
class BaseModel(abc.ABC):
    """链路预测模型基类。

    子类必须实现：fit, predict_proba
    """
    model_name: str = "base"

    def __init__(self, **params):
        self.params: Dict[str, Any] = params
        self._threshold: float = 0.5
        self._fitted: bool = False

    # -------------------------------------------------------------- #
    #  抽象接口
    # -------------------------------------------------------------- #
    @abc.abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseModel":
        """训练模型。"""

    @abc.abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """返回正类概率，shape (n_samples,)。"""

    # -------------------------------------------------------------- #
    #  自适应阈值
    # -------------------------------------------------------------- #
    def calibrate_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        metric: str = "f1",
        n_thresholds: int = 100,
    ) -> float:
        """在验证集上搜索最优分类阈值。

        Parameters
        ----------
        metric : str
            优化目标，支持 "f1", "accuracy", "precision", "recall"。
        n_thresholds : int
            搜索的阈值数量。

        Returns
        -------
        float : 最优阈值
        """
        from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

        proba = self.predict_proba(X_val)
        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        best_score, best_thresh = -1.0, 0.5

        metric_fn = {
            "f1": lambda y, p: f1_score(y, p, zero_division=0),
            "accuracy": accuracy_score,
            "precision": lambda y, p: precision_score(y, p, zero_division=0),
            "recall": lambda y, p: recall_score(y, p, zero_division=0),
        }.get(metric)

        if metric_fn is None:
            raise ValueError(f"不支持的 metric: {metric}，可选：f1, accuracy, precision, recall")

        for t in thresholds:
            preds = (proba >= t).astype(int)
            score = metric_fn(y_val, preds)
            if score > best_score:
                best_score, best_thresh = score, t

        self._threshold = best_thresh
        logger.info("自适应阈值校准完成：threshold=%.4f, %s=%.4f", best_thresh, metric, best_score)
        return best_thresh

    def predict(self, X: np.ndarray) -> np.ndarray:
        """使用当前阈值进行二分类预测。"""
        return (self.predict_proba(X) >= self._threshold).astype(int)

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float):
        self._threshold = float(value)

    def save(self, path: str):
        """保存模型到文件（pickle）。"""
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("模型已保存至 %s", path)

    @classmethod
    def load(cls, path: str) -> "BaseModel":
        """从文件加载模型。"""
        import pickle
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("模型已从 %s 加载", path)
        return obj

    def __repr__(self):
        return f"{self.__class__.__name__}(threshold={self._threshold:.4f}, params={self.params})"
