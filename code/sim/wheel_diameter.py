"""Выбор диаметра колеса MONE методом функции желательности.

Метод: Derringer G., Suich R. Simultaneous Optimization of Several Response Variables //
Journal of Quality Technology. 1980. DOI 10.1080/00224065.1980.11980968.
Каждый критерий переводится в желательность d_i от 0 до 1, итог - среднее геометрическое.

Запуск:
    python sim/wheel_diameter.py            таблица в консоль
    python sim/wheel_diameter.py --plot     + график wheel_diameter.png (нужен matplotlib)

Все параметры ниже - исходные данные. Помеченные "оценка" нужно уточнить замером
или обоснованием, иначе положение максимума может сместиться.
"""
from __future__ import annotations

import argparse

import numpy as np

# --- Исходные данные ---------------------------------------------------------
CPR = 409          # отсчетов энкодера на оборот вала, замер 2026-12-02 (РШ-15)
N_RPM = 140.0      # об/мин вала без нагрузки при ~5,4 В после L298N - оценка (640 об/мин при 24 В)
V_WORK = 100.0     # мм/с, рабочая скорость = ограничение Т-10
DIAM_TOL = 0.2     # мм, допуск диаметра колеса (печать + резина) - оценка

# Пороги желательности: (значение при d=0, значение при d=1) - оценка, обосновать в главе 3
RES_BAD, RES_GOOD = 1.0, 0.25      # мм на отсчет
PWM_BAD, PWM_GOOD = 0.10, 0.40     # доля ШИМ на рабочей скорости
PWM_MAX = 0.90                     # выше - нет запаса на разгон и регулирование, d=0
CLR_BAD, CLR_GOOD = 30.0, 55.0     # диаметр, мм (клиренс)
TOL_BAD, TOL_GOOD = 1.0, 0.2       # относительная ошибка расстояния от допуска, %


def ramp(x, bad, good):
    """Линейная желательность: 0 при x=bad, 1 при x=good, работает в обе стороны."""
    return np.clip((np.asarray(x, float) - bad) / (good - bad), 0.0, 1.0)


def evaluate(d_mm: np.ndarray) -> dict[str, np.ndarray]:
    res = np.pi * d_mm / CPR                       # мм на отсчет
    v_max = N_RPM * np.pi * d_mm / 60.0            # мм/с
    pwm = V_WORK / v_max                           # доля ШИМ на рабочей скорости
    tol = DIAM_TOL / d_mm * 100.0                  # % ошибки расстояния

    d1 = ramp(res, RES_BAD, RES_GOOD)
    d2 = np.where(pwm > PWM_MAX, 0.0, ramp(pwm, PWM_BAD, PWM_GOOD))
    d3 = ramp(d_mm, CLR_BAD, CLR_GOOD)
    d4 = ramp(tol, TOL_BAD, TOL_GOOD)
    total = (d1 * d2 * d3 * d4) ** 0.25
    return dict(D=d_mm, res=res, pwm=pwm, tol=tol, d1=d1, d2=d2, d3=d3, d4=d4, total=total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="сохранить график wheel_diameter.png")
    ap.add_argument("--dmin", type=float, default=30)
    ap.add_argument("--dmax", type=float, default=100)
    ap.add_argument("--step", type=float, default=5)
    args = ap.parse_args()

    r = evaluate(np.arange(args.dmin, args.dmax + 1e-9, args.step))
    print(" D,мм  мм/отсч  ШИМ,%   d1    d2    d3    d4   итог")
    for i in range(len(r["D"])):
        print(f"{r['D'][i]:5.0f}  {r['res'][i]:7.3f}  {r['pwm'][i]*100:5.1f}  "
              f"{r['d1'][i]:.2f}  {r['d2'][i]:.2f}  {r['d3'][i]:.2f}  {r['d4'][i]:.2f}  {r['total'][i]:.2f}")
    best = int(np.argmax(r["total"]))
    print(f"\nМаксимум: D = {r['D'][best]:.0f} мм, желательность {r['total'][best]:.2f}")

    if args.plot:
        import matplotlib.pyplot as plt

        fine = evaluate(np.linspace(args.dmin, args.dmax, 300))
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = {"d1": "d1 разрешение одометрии", "d2": "d2 запас ШИМ на 10 см/с",
                  "d3": "d3 клиренс", "d4": "d4 допуск диаметра"}
        for k, lab in labels.items():
            ax.plot(fine["D"], fine[k], lw=1, ls="--", label=lab)
        ax.plot(fine["D"], fine["total"], lw=2.5, color="k", label="Итог (среднее геометрическое)")
        ax.axvline(r["D"][best], color="k", lw=0.8, ls=":")
        ax.set_xlabel("Диаметр колеса, мм")
        ax.set_ylabel("Желательность")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig("wheel_diameter.png", dpi=200)
        print("График: wheel_diameter.png")


if __name__ == "__main__":
    main()
