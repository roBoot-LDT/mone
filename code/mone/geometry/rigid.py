"""Подгонка жесткого преобразования (поворот + сдвиг) между двумя наборами точек.

Метод Umeyama (1991): МНК-оценка поворота R, сдвига t и (по желанию) масштаба s,
при которых s * R @ p + t ближе всего к q. Единицы - мм.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RigidTransform:
    """q = scale * R @ p + t"""

    R: np.ndarray  # 3x3
    t: np.ndarray  # 3
    scale: float = 1.0

    def apply(self, points: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(points, dtype=float))
        return self.scale * p @ self.R.T + self.t

    @property
    def yaw_deg(self) -> float:
        """Поворот вокруг вертикали, град (для отчета)."""
        return float(np.degrees(np.arctan2(self.R[1, 0], self.R[0, 0])))


def fit_rigid(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> RigidTransform:
    """Найти преобразование src -> dst. src, dst: массивы Nx3, N >= 3, точки не на одной линии."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"нужны два массива Nx3 одного размера, получено {src.shape} и {dst.shape}")
    n = src.shape[0]
    if n < 3:
        raise ValueError("нужно минимум 3 точки")

    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d

    # Вырожденная геометрия: точки на одной линии - поворот вокруг этой линии не определен
    sv = np.linalg.svd(xs, compute_uv=False)
    if sv[1] < 1e-6 * max(sv[0], 1e-12):
        raise ValueError("точки лежат на одной линии - поворот не определяется")

    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0  # защита от отражения вместо поворота
    R = U @ S @ Vt

    if with_scale:
        var_s = (xs**2).sum() / n
        scale = float(np.trace(np.diag(D) @ S) / var_s)
    else:
        scale = 1.0
    t = mu_d - scale * R @ mu_s
    return RigidTransform(R=R, t=t, scale=scale)
