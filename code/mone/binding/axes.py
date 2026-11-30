"""Привязка системы Lighthouse к осям здания (Т-12, критерий - РШ-14).

Вход: опорные знаки с координатами в осях здания (X, Y на плите, Z = 0) и те же
знаки, измеренные трекером (острие щупа) в системе Lighthouse. Все в мм.
Выход: преобразование Lighthouse -> оси и проверка годности.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mone.geometry.rigid import RigidTransform, fit_rigid

MIN_MARKS = 4          # РШ-14: не менее 4 знаков
LIMIT_MM = 2.0         # РШ-14: невязка и ошибка без одного знака - не более 2 мм


@dataclass
class MarkReport:
    name: str
    residual_mm: float      # невязка в плане (XY) при подгонке по всем знакам
    residual_z_mm: float    # по высоте - для диагностики (наклон, щуп)
    loo_mm: float           # ошибка на знаке, исключенном из подгонки


@dataclass
class BindingResult:
    transform: RigidTransform
    marks: list[MarkReport]
    scale_diag: float                       # масштаб при подгонке с масштабом, должен быть около 1
    problems: list[str] = field(default_factory=list)

    @property
    def max_residual_mm(self) -> float:
        return max(m.residual_mm for m in self.marks)

    @property
    def max_loo_mm(self) -> float:
        return max(m.loo_mm for m in self.marks)

    @property
    def ok(self) -> bool:
        return not self.problems


def _xy_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[..., :2] - b[..., :2], axis=-1)


def bind_to_axes(
    reference: dict[str, tuple[float, float]],
    measured: dict[str, tuple[float, float, float]],
    limit_mm: float = LIMIT_MM,
) -> BindingResult:
    """reference: имя -> (X, Y) в осях; measured: имя -> (x, y, z) в системе Lighthouse."""
    names = [n for n in reference if n in measured]
    missing = sorted(set(reference) ^ set(measured))
    if len(names) < MIN_MARKS:
        raise ValueError(f"общих знаков {len(names)}, нужно не менее {MIN_MARKS}")

    ref = np.array([[*reference[n], 0.0] for n in names], dtype=float)
    lh = np.array([measured[n] for n in names], dtype=float)

    T = fit_rigid(lh, ref)
    fitted = T.apply(lh)
    res_xy = _xy_err(fitted, ref)
    res_z = np.abs(fitted[:, 2] - ref[:, 2])

    # Проверка без одного знака: подгонка по остальным, ошибка на выброшенном
    loo = np.empty(len(names))
    for i in range(len(names)):
        keep = np.arange(len(names)) != i
        try:
            Ti = fit_rigid(lh[keep], ref[keep])
            loo[i] = _xy_err(Ti.apply(lh[i])[0], ref[i])
        except ValueError:  # остальные знаки на одной линии
            loo[i] = np.inf

    scale = fit_rigid(lh, ref, with_scale=True).scale

    marks = [MarkReport(n, float(r), float(z), float(l)) for n, r, z, l in zip(names, res_xy, res_z, loo)]
    problems: list[str] = []
    if missing:
        problems.append(f"знаки без пары (не учтены): {', '.join(missing)}")
    for m in marks:
        if m.residual_mm > limit_mm:
            problems.append(f"{m.name}: невязка {m.residual_mm:.2f} мм > {limit_mm} мм")
        if m.loo_mm > limit_mm:
            problems.append(f"{m.name}: ошибка без знака {m.loo_mm:.2f} мм > {limit_mm} мм")
    return BindingResult(transform=T, marks=marks, scale_diag=scale, problems=problems)


def format_report(r: BindingResult) -> str:
    lines = [
        f"Привязка: {'ГОДНА' if r.ok else 'НЕ ГОДНА'}",
        f"Поворот вокруг вертикали: {r.transform.yaw_deg:.3f} град, масштаб (диагностика): {r.scale_diag:.6f}",
        "Знак      невязка, мм   без знака, мм   по высоте, мм",
    ]
    for m in r.marks:
        lines.append(f"{m.name:<9} {m.residual_mm:>11.2f}   {m.loo_mm:>13.2f}   {m.residual_z_mm:>13.2f}")
    lines += [f"! {p}" for p in r.problems]
    return "\n".join(lines)
