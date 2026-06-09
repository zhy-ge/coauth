#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LightGBM 链路预测模型（推荐用于大规模数据）。
"""
from __future__ import annotations
import logging
import numpy as np
from lib.link.model_base import BaseModel, register_model

logger = logging.getLogger(__name__)


@register_model("lightgbm")
class LightGBMModel(BaseModel):
    """LightGBM 分类器。

    Parameters
    ----------
    n_estimators : int, default 300
    learning_rate : float, default 0.05
    num_leaves : int, default 31
    max_depth : int, default -1
    min_child_samples : int, default 5
        每个叶子节点最少样本数，链路预测建议设小一点（5~10）。
    subsample : float, default 0.8
    colsample_bytree : float, default 0.8
    reg_alpha : float, default 0.1
    reg_lambda : float, default 0.1
    class_weight : str or None, default "balanced"
    n_jobs : int, default -1
    random_state : int, default 42
    early_stopping_rounds : int or None, default 50
    verbose_eval : int, default 100
        每隔多少轮打印一次日志（-1=不打印）。
    """

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = -1,
        min_child_samples: int = 5,       # ← 修复：从20降到5
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 0.1,
        class_weight: str = "balanced",
        n_jobs: int = -1,
        random_state: int = 42,
        early_stopping_rounds: int = 50,
        verbose_eval: int = 100,          # ← 修复：改名避免与lgbm内部冲突
        **params,
    ):
        # ★ 关键修复：early_stopping_rounds 和 verbose_eval 单独存储，
        #   不放入 self.params（self.params 只存 LGBMClassifier 的参数）
        self._early_stopping_rounds = early_stopping_rounds
        self._verbose_eval = verbose_eval

        super().__init__(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            class_weight=class_weight,
            n_jobs=n_jobs,
            random_state=random_state,
            # ★ 不再把 early_stopping_rounds/verbose 放进 params
            **params,
        )
        self._model = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set=None,
    ) -> "LightGBMModel":
        """训练 LightGBM 模型。

        Parameters
        ----------
        X, y     : 训练数据
        eval_set : (X_val, y_val) or None，提供时启用 early stopping
        """
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("请安装 lightgbm：pip install lightgbm")

        logger.info(
            "LightGBM: 开始训练 (samples=%d, features=%d, "
            "num_leaves=%d, min_child_samples=%d)...",
            X.shape[0], X.shape[1],
            self.params.get("num_leaves", 31),
            self.params.get("min_child_samples", 5),
        )

        # ★ 直接用 self.params，不再 pop（避免破坏参数字典）
        model_params = dict(self.params)   # 浅拷贝，不影响原始参数

        # 构建回调
        callbacks = []
        if self._verbose_eval > 0:
            callbacks.append(lgb.log_evaluation(period=self._verbose_eval))
        if eval_set is not None and self._early_stopping_rounds:
            callbacks.append(
                lgb.early_stopping(
                    stopping_rounds=self._early_stopping_rounds,
                    verbose=True,
                )
            )

        self._model = lgb.LGBMClassifier(**model_params)

        fit_kwargs = {}
        if callbacks:
            fit_kwargs["callbacks"] = callbacks
        if eval_set is not None:
            fit_kwargs["eval_set"] = [eval_set]

        self._model.fit(X, y, **fit_kwargs)

        self._fitted = True
        logger.info(
            "LightGBM: 训练完成，最优迭代=%s",
            getattr(self._model, "best_iteration_", "N/A"),
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit()。")
        return self._model.predict_proba(X)[:, 1]

    def feature_importances(self) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("模型尚未训练。")
        return self._model.feature_importances_
