"""ПИ-02: точность позиции трекера на координатной плите (оснастка).

Трекер стоит на каретке, каретка штифтами в двух соседних отверстиях одного ряда плиты.
Опорная координата точки = середина между двумя отверстиями (центр трекера), в мм плиты.
Скрипт по команде записывает несколько секунд в каждой точке, усредняет, а в конце
подгоняет все точки к плите ядром Т-12 (поворот + сдвиг) и печатает невязки = ошибку.

Нужен запущенный SteamVR. pip install openvr numpy
Запуск из папки code:
    python tools/grid_test.py --out ПИ-02.csv
    python tools/grid_test.py --out ПИ-02.csv --pitch 50.08   шаг плиты по замеру штангенциркулем

В каждой точке вводишь метку - номера узлов под штифтами, например "0,0" = штифты в узлах
(0,0) и (50,0), каретка вдоль X. Пустой ввод - конец записи и расчет. Метку можно повторять
(повтор той же точки = проверка повторяемости).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import openvr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mone.binding.axes import bind_to_axes, format_report  # noqa: E402


def read_pose(vrsys, tr):
    p = vrsys.getDeviceToAbsoluteTrackingPose(
        openvr.TrackingUniverseRawAndUncalibrated, 0, openvr.k_unMaxTrackedDeviceCount)[tr]
    m = p.mDeviceToAbsoluteTracking
    ok = p.bPoseIsValid and p.eTrackingResult == openvr.TrackingResult_Running_OK
    return ok, np.array([m[0][3], m[1][3], m[2][3]]) * 1000.0


def record_point(vrsys, tr, seconds, hz):
    pts, bad = [], 0
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        ok, xyz = read_pose(vrsys, tr)
        if ok:
            pts.append(xyz)
        else:
            bad += 1
        time.sleep(1.0 / hz)
    return np.array(pts), bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="CSV с усредненными точками")
    ap.add_argument("--pitch", type=float, default=50.0, help="шаг плиты, мм (по замеру)")
    ap.add_argument("--settle", type=float, default=3.0, help="пауза после установки, с")
    ap.add_argument("--seconds", type=float, default=5.0, help="запись в точке, с")
    ap.add_argument("--hz", type=float, default=20.0)
    args = ap.parse_args()

    openvr.init(openvr.VRApplication_Other)
    vrsys = openvr.VRSystem()
    trackers = [i for i in range(openvr.k_unMaxTrackedDeviceCount)
                if vrsys.getTrackedDeviceClass(i) == openvr.TrackedDeviceClass_GenericTracker]
    if not trackers:
        print("Трекер не найден.")
        return
    tr = trackers[0]

    rows = []
    reference, measured = {}, {}
    try:
        while True:
            lab = input("\nМетка (узел левого штифта 'X,Y' в мм, пусто - конец): ").strip()
            if not lab:
                break
            try:
                nx, ny = (float(v) for v in lab.replace(";", ",").split(","))
            except ValueError:
                print("Формат: 0,0 или 50,100")
                continue
            # центр трекера - середина между узлами (nx,ny) и (nx+50,ny); масштаб по замеру шага
            k = args.pitch / 50.0
            ref = ((nx + 25.0) * k, ny * k)
            print(f"Убери руки. Пауза {args.settle:.0f} с, затем запись {args.seconds:.0f} с...")
            time.sleep(args.settle)
            pts, bad = record_point(vrsys, tr, args.seconds, args.hz)
            if len(pts) < 5 or bad:
                print(f"Плохая запись: OK {len(pts)}, сбоев {bad}. Повтори эту точку.")
                continue
            m = pts.mean(axis=0)
            sd = np.linalg.norm(pts.std(axis=0, ddof=1))
            n_same = sum(1 for r in rows if r[0].split("#")[0] == lab)
            name = lab if n_same == 0 else f"{lab}#{n_same + 1}"
            rows.append((name, ref[0], ref[1], *m, sd, len(pts)))
            print(f"{name}: шум 3D {sd:.2f} мм, замеров {len(pts)}")
            if n_same == 0:
                reference[name] = ref
                measured[name] = tuple(m)
    except KeyboardInterrupt:
        pass
    finally:
        openvr.shutdown()

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "ref_x_mm", "ref_y_mm", "lh_x_mm", "lh_y_mm", "lh_z_mm", "noise_mm", "n"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.2f}", f"{r[2]:.2f}", *(f"{v:.3f}" for v in r[3:6]), f"{r[6]:.3f}", r[7]])
    print(f"\nЗаписано: {args.out}")

    if len(reference) >= 4:
        res = bind_to_axes(reference, measured)
        print("\n" + format_report(res))
        e = np.array([mk.residual_mm for mk in res.marks])
        print(f"\nОшибка в плане: средняя {np.sqrt((e**2).mean()):.2f} мм, "
              f"95% {np.percentile(e, 95):.2f} мм, макс {e.max():.2f} мм")
        # повторяемость: повторные точки против первых
        for r in rows:
            if "#" in r[0]:
                base = measured[r[0].split("#")[0]]
                d = np.linalg.norm(np.array(r[3:6]) - np.array(base))
                print(f"Повтор {r[0]}: отличие от первой записи {d:.2f} мм")
    else:
        print("Для расчета нужно не менее 4 разных точек.")


if __name__ == "__main__":
    main()
