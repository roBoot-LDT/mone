"""Координаты Vive Tracker через libsurvive (без SteamVR): вывод и статистика как в tracker_pose.py.

Нужен Python 3.9 или 3.10:  pip install pysurvive --no-deps   и   pip install numpy
SteamVR должен быть полностью закрыт.
Запуск:
    python survive_pose.py --seconds 30                      статистика за 30 с
    python survive_pose.py --seconds 30 --csv static.csv     то же с записью в файл
Все незнакомые флаги уходят в libsurvive, например --force-calibrate после перестановки станций.
"""
import argparse
import csv
import sys
import time

import numpy as np
import pysurvive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--wait", type=float, default=90, help="сколько ждать первую позицию, с")
    ap.add_argument("--csv")
    args, rest = ap.parse_known_args()

    ctx = pysurvive.SimpleContext([sys.argv[0]] + rest)
    data = {}
    seen = set()
    start, t0 = time.monotonic(), None
    while ctx.Running():
        now = time.monotonic()
        if t0 is None and now - start > args.wait:
            print("Позиции трекера нет. Проверь: SteamVR закрыт, трекер включен, обе станции видны.")
            break
        if t0 is not None and now - t0 >= args.seconds:
            break
        obj = ctx.NextUpdated()
        if not obj:
            time.sleep(0.001)
            continue
        name = obj.Name().decode()
        if name not in seen:
            seen.add(name)
            print("Устройство:", name)
        if name.startswith("LH"):          # станции пропускаем
            continue
        pose, _ = obj.Pose()
        p = [pose.Pos[i] * 1000 for i in range(3)]
        if not any(p):
            continue
        if t0 is None:
            t0 = now
            print(f"Есть позиция. Запись {args.seconds:.0f} с, не двигай трекер...")
        data.setdefault(name, []).append((now - t0, *p))

    for name, rows in data.items():
        a = np.array(rows)
        if len(a) < 10:
            continue
        t, x = a[:, 0], a[:, 1:]
        m, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
        r = np.linalg.norm(x - m, axis=1)
        drift = np.linalg.norm([np.polyfit(t, x[:, k], 1)[0] for k in range(3)]) * 60
        print(f"\n{name}: замеров {len(a)} за {t[-1]:.1f} с")
        print(f"Среднее, мм:   X {m[0]:.2f}   Y {m[1]:.2f}   Z {m[2]:.2f}")
        print(f"σ, мм:         X {sd[0]:.2f}   Y {sd[1]:.2f}   Z {sd[2]:.2f}")
        print(f"Шум 3D, мм:    среднее {np.sqrt((r**2).mean()):.2f}   95% {np.percentile(r, 95):.2f}   макс {r.max():.2f}")
        print(f"Уход, мм/мин:  {drift:.2f}")
    if args.csv and data:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["device", "t_s", "x_mm", "y_mm", "z_mm"])
            for name, rows in data.items():
                w.writerows([name, f"{r[0]:.4f}", *(f"{v:.3f}" for v in r[1:])] for r in rows)
        print("Записано:", args.csv)


if __name__ == "__main__":
    main()
