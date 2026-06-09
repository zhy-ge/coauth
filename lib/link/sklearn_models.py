#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 scikit-learn 的链路预测模型。
已注册：random_forest, logistic_regression, gradient_boosting
"""
from __future__ import annotations
import logging
import numpy as np
from lib.link.model_base import BaseModel, register_model

logger = logging.getLogger(__name__)


@register_model("random_forest")
class RandomForestModel(BaseModel):
    """随机森林分类器。

    Parameters
    ----------
    n_estimators : int, default 200
    max_depth : int or None, default None
    min_samples_leaf : int, default 1
    n_jobs : int, default -1
    class_weight : str or None, default "balanced"
    random_state : int, default 42
    """
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth=None,
        min_samples_leaf: int = 1,
        n_jobs: int = -1,
        class_weight: str = "balanced",
        random_state: int = 42,
        **params,
    ):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            class_weight=class_weight,
            random_state=random_state,
            **params,
        )
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestModel":
        from sklearn.ensemble import RandomForestClassifier
        logger.info("RandomForest: 开始训练 (samples=%d, features=%d)...", *X.shape)
        self._model = RandomForestClassifier(**{
            k: v for k, v in self.params.items()
        })
        self._model.fit(X, y)
        self._fitted = True
        logger.info("RandomForest: 训练完成。")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit()。")
        return self._model.predict_proba(X)[:, 1]

    def feature_importances(self):
        if self._model is None:
            raise RuntimeError("模型尚未训练。")
        return self._model.feature_importances_


@register_model("logistic_regression")
class LogisticRegressionModel(BaseModel):
    """逻辑回归分类器。

    Parameters
    ----------
    C : float, default 1.0
    max_iter : int, default 1000
    class_weight : str or None, default "balanced"
    solver : str, default "lbfgs"
    n_jobs : int, default -1
    """
    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: str = "balanced",
        solver: str = "lbfgs",
        n_jobs: int = -1,
        **params,
    ):
        super().__init__(C=C, max_iter=max_iter, class_weight=class_weight,
                         solver=solver, n_jobs=n_jobs, **params)
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        import numpy as np
        logger.info("LogisticRegression: 开始训练 (samples=%d, features=%d)...", *X.shape)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)
        self._model = LogisticRegression(**{k: v for k, v in self.params.items()})
        self._model.fit(X_scaled, y)
        self._fitted = True
        logger.info("LogisticRegression: 训练完成。")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("模型尚未训练。")
        X_scaled = self._scaler.transform(X)
        return self._model.predict_proba(X_scaled)[:, 1]


@register_model("gradient_boosting")
class GradientBoostingModel(BaseModel):
    """sklearn GradientBoostingClassifier（小数据集备用）。

    大数据集建议使用 lightgbm 模型。
    """
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        subsample: float = 0.8,
        random_state: int = 42,
        **params,
    ):
        super().__init__(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            random_state=random_state,
            **params,
        )
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingModel":
        from sklearn.ensemble import GradientBoostingClassifier
        logger.info("GradientBoosting: 开始训练 (samples=%d, features=%d)...", *X.shape)
        self._model = GradientBoostingClassifier(**{k: v for k, v in self.params.items()})
        self._model.fit(X, y)
        self._fitted = True
        logger.info("GradientBoosting: 训练完成。")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("模型尚未训练。")
        return self._model.predict_proba(X)[:, 1]
