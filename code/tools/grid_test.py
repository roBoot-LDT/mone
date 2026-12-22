"""Точность и повторяемость позиции трекера на координатной плите (оснастка, ПИ-02...ПИ-04).

Трекер закреплен на каретке, каретка штифтами в двух соседних отверстиях одного ряда плиты
(вдоль X, круглый штифт слева). Метка точки - узел под левым штифтом, например "0,200".
Скрипт в каждой точке выжидает паузу, пишет несколько секунд и усредняет. В конце подгоняет
точки к плите ядром Т-12 (поворот + сдвиг) и печатает ошибку в плане.

Нужен запущенный SteamVR. pip install openvr numpy
Запуск из папки code:
    python tools/grid_test.py --out ПИ-04.csv --pitch 49.59             сетка
    python tools/grid_test.py --out ПИ-04п.csv --repeat 10 --pitch 49.59 повторяемость посадки

Защиты (по опыту ПИ-02, ПИ-03):
- контроль шума неподвижного трекера перед началом (--check, --noise-max);
- позы станций в каждой записи: если станция сдвинулась (задели), скрипт предупреждает
  и начинает новый кусок - каждый кусок считается отдельно;
- проверка расстояния до предыдущей точки: если оно не совпадает с плитой, скорее всего
  неверная метка или каретка села не до конца - запись можно удалить сразу.
Кроме сырой системы SteamVR в CSV пишутся координаты относительно станции с меньшим
серийным номером: в ней прыжки системы координат должны исчезать (проверяется в конце).

Режим --repeat N: одна точка, N раз снять и поставить каретку. Разброс = повторяемость
посадки (без ошибки Lighthouse между разными точками).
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


# ---------- чтение SteamVR ----------

def to_matrix(m34) -> np.ndarray:
    """Матрица 3x4 OpenVR -> 4x4, перевод в мм."""
    T = np.eye(4)
    for r in range(3):
        for c in range(3):
            T[r, c] = m34[r][c]
        T[r, 3] = m34[r][3] * 1000.0
    return T


def serial(vrsys, i: int) -> str:
    return vrsys.getStringTrackedDeviceProperty(i, openvr.Prop_SerialNumber_String)


def record(vrsys, tr, stations, seconds, hz):
    """Запись: сырые точки, точки относительно станции, сбои, последние позы станций."""
    raw, rel, bad = [], [], 0
    st_last = [None] * len(stations)
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        poses = vrsys.getDeviceToAbsoluteTrackingPose(
            openvr.TrackingUniverseRawAndUncalibrated, 0, openvr.k_unMaxTrackedDeviceCount)
        for k, s in enumerate(stations):
            if poses[s].bPoseIsValid:
                st_last[k] = to_matrix(poses[s].mDeviceToAbsoluteTracking)
        p = poses[tr]
        if p.bPoseIsValid and p.eTrackingResult == openvr.TrackingResult_Running_OK:
            T = to_matrix(p.mDeviceToAbsoluteTracking)
            raw.append(T[:3, 3])
            if st_last and st_last[0] is not None:
                rel.append((np.linalg.inv(st_last[0]) @ T)[:3, 3])
        else:
            bad += 1
        time.sleep(1.0 / hz)
    return np.array(raw), np.array(rel), bad, st_last


def noise_stats(pts: np.ndarray) -> tuple[float, float, float]:
    """Шум 3D: СКО расстояний до среднего, 95%, макс."""
    r = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
    return float(np.sqrt((r ** 2).mean())), float(np.percentile(r, 95)), float(r.max())


def station_shift(A, B) -> tuple[float, float]:
    """Сдвиг позы станции: мм и град."""
    if A is None or B is None:
        return float("nan"), float("nan")
    d = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    R = A[:3, :3].T @ B[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))
    return d, ang


def max_shift(ref, cur) -> tuple[float, float]:
    sh = [station_shift(a, b) for a, b in zip(ref, cur)]
    sh = [s for s in sh if not np.isnan(s[0])]
    if not sh:
        return float("nan"), float("nan")
    return max(s[0] for s in sh), max(s[1] for s in sh)


# ---------- отчет ----------

def error_line(res) -> str:
    e = np.array([m.residual_mm for m in res.marks])
    return (f"Ошибка в плане: средняя {e.mean():.2f} мм, СКО {np.sqrt((e ** 2).mean()):.2f} мм, "
            f"95% {np.percentile(e, 95):.2f} мм, макс {e.max():.2f} мм")


def fit_and_print(title, rows, key):
    """Подгонка по первым записям каждой метки. key: 'raw' или 'rel'."""
    reference, measured = {}, {}
    for r in rows:
        if r["label"] not in reference and r[key] is not None:
            reference[r["label"]] = r["ref"]
            measured[r["label"]] = tuple(r[key])
    print(f"\n=== {title}: точек {len(reference)} ===")
    if len(reference) < 4:
        print("Для расчета нужно не менее 4 разных точек.")
        return
    try:
        res = bind_to_axes(reference, measured)
    except ValueError as e:
        print(f"Расчет невозможен: {e}")
        return
    print(format_report(res))
    print(error_line(res))


def spread_print(title, pts: np.ndarray):
    m = pts.mean(axis=0)
    r = np.linalg.norm(pts - m, axis=1)
    sd = pts.std(axis=0, ddof=1)
    print(f"{title}: записей {len(pts)}, отклонение от среднего: СКО {np.sqrt((r ** 2).mean()):.2f} мм, "
          f"макс {r.max():.2f} мм; σ по осям {sd[0]:.2f} / {sd[1]:.2f} / {sd[2]:.2f} мм")


# ---------- основная программа ----------

def ask(prompt: str) -> str:
    return input(prompt).strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="CSV с усредненными точками")
    ap.add_argument("--pitch", type=float, default=50.0, help="шаг плиты, мм (по замеру)")
    ap.add_argument("--settle", type=float, default=3.0, help="пауза после установки, с")
    ap.add_argument("--seconds", type=float, default=5.0, help="запись в точке, с")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--check", type=float, default=20.0, help="контроль шума перед началом, с (0 - без)")
    ap.add_argument("--noise-max", type=float, default=0.5, help="порог шума контроля, мм")
    ap.add_argument("--station-tol", type=float, default=1.0, help="допустимый сдвиг станции, мм")
    ap.add_argument("--station-tol-deg", type=float, default=0.05, help="допустимый поворот станции, град")
    ap.add_argument("--step-tol", type=float, default=3.0, help="допуск расстояния до предыдущей точки, мм")
    ap.add_argument("--repeat", type=int, default=0, help="режим повторяемости: N посадок одной точки")
    args = ap.parse_args()
    k = args.pitch / 50.0

    openvr.init(openvr.VRApplication_Other)
    vrsys = openvr.VRSystem()
    rows = []
    try:
        cls = vrsys.getTrackedDeviceClass
        trackers = [i for i in range(openvr.k_unMaxTrackedDeviceCount)
                    if cls(i) == openvr.TrackedDeviceClass_GenericTracker]
        stations = sorted((i for i in range(openvr.k_unMaxTrackedDeviceCount)
                           if cls(i) == openvr.TrackedDeviceClass_TrackingReference),
                          key=lambda i: serial(vrsys, i))
        if not trackers:
            print("Трекер не найден.")
            return
        tr = trackers[0]
        print(f"Трекер {serial(vrsys, tr)}, станций {len(stations)}: "
              f"{', '.join(serial(vrsys, s) for s in stations)}")
        if len(stations) < 2:
            print("Внимание: видно меньше двух станций.")

        # 1. Контроль шума
        if args.check > 0:
            input(f"\nКонтроль шума: трекер неподвижно на плите, отойди. Enter - запись {args.check:.0f} с")
            raw, _, bad, _ = record(vrsys, tr, stations, args.check, args.hz)
            if len(raw) < 5:
                print("Трекинга нет.")
                return
            rms, p95, mx = noise_stats(raw)
            print(f"Шум 3D: среднее {rms:.2f} мм, 95% {p95:.2f} мм, макс {mx:.2f} мм, сбоев {bad}")
            if rms > args.noise_max and ask(f"Шум выше {args.noise_max} мм. Продолжить? (y/N): ") != "y":
                return

        _, _, _, st_ref = record(vrsys, tr, stations, 0.3, args.hz)   # опорные позы станций
        st_start = list(st_ref)
        seg = 1

        # 2. Записи
        n_total = args.repeat if args.repeat else 10 ** 9
        rep_label = None
        while args.repeat and not rep_label:
            rep_label = input("\nМетка точки для повторяемости (например 50,100): ").strip()
        i = 0
        while i < n_total:
            if args.repeat:
                cmd = ask(f"\n[{i + 1}/{args.repeat}] Сними каретку, поставь снова, убери руки. "
                          f"Enter - запись, q - стоп: ")
                if cmd == "q":
                    break
                lab = rep_label
            else:
                lab = input("\nМетка (узел левого штифта 'X,Y', пусто - конец): ").strip()
                if not lab:
                    break
            try:
                nx, ny = (float(v) for v in lab.replace(";", ",").split(","))
            except ValueError:
                print("Формат: 0,0 или 50,100")
                if args.repeat:
                    return
                continue
            ref = ((nx + 25.0) * k, ny * k)   # центр трекера - середина между узлами

            print(f"Пауза {args.settle:.0f} с, затем запись {args.seconds:.0f} с...")
            time.sleep(args.settle)
            raw, rel, bad, st_now = record(vrsys, tr, stations, args.seconds, args.hz)
            if len(raw) < 5 or bad:
                print(f"Плохая запись: OK {len(raw)}, сбоев {bad}. Повтори эту точку.")
                continue
            m = raw.mean(axis=0)
            mr = rel.mean(axis=0) if len(rel) else None
            sd = noise_stats(raw)[0]

            # сдвиг станций относительно начала куска
            d_mm, d_deg = max_shift(st_ref, st_now)
            if d_mm > args.station_tol or d_deg > args.station_tol_deg:
                seg += 1
                print(f"!!! Станции сдвинулись: {d_mm:.1f} мм / {d_deg:.2f} град. "
                      f"Начат кусок {seg}. Проверь станции, подтяни головки.")
                st_ref = list(st_now)
            s_mm, s_deg = max_shift(st_start, st_now)

            n_same = sum(1 for r in rows if r["label"] == lab)
            name = lab if n_same == 0 else f"{lab}#{n_same + 1}"
            row = dict(name=name, label=lab, seg=seg, ref=ref, raw=m, rel=mr, noise=sd, n=len(raw),
                       st_mm=s_mm, st_deg=s_deg)
            msg = f"{name}: шум {sd:.2f} мм, замеров {len(raw)}, кусок {seg}"

            # проверка расстояния до предыдущей записи того же куска
            prev = next((r for r in reversed(rows) if r["seg"] == seg), None)
            if prev is not None:
                d_lh = float(np.linalg.norm(m - prev["raw"]))
                d_pl = float(np.hypot(ref[0] - prev["ref"][0], ref[1] - prev["ref"][1]))
                msg += f", до {prev['name']}: {d_lh:.1f} мм (по плите {d_pl:.1f})"
                print(msg)
                if abs(d_lh - d_pl) > args.step_tol:
                    print(f"!!! Расхождение {d_lh - d_pl:+.1f} мм > {args.step_tol} мм: "
                          f"неверная метка, каретка села не до конца или трекер шатается.")
                    if ask("d - удалить запись, Enter - оставить: ") == "d":
                        print("Удалено.")
                        continue
            else:
                print(msg)
            rows.append(row)
            i += 1
    except KeyboardInterrupt:
        pass
    finally:
        openvr.shutdown()

    # 3. CSV
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "segment", "ref_x_mm", "ref_y_mm", "lh_x_mm", "lh_y_mm", "lh_z_mm",
                    "st_x_mm", "st_y_mm", "st_z_mm", "noise_mm", "n", "station_shift_mm", "station_shift_deg"])
        for r in rows:
            rel = r["rel"] if r["rel"] is not None else [float("nan")] * 3
            w.writerow([r["name"], r["seg"], f"{r['ref'][0]:.2f}", f"{r['ref'][1]:.2f}",
                        *(f"{v:.3f}" for v in r["raw"]), *(f"{v:.3f}" for v in rel),
                        f"{r['noise']:.3f}", r["n"], f"{r['st_mm']:.2f}", f"{r['st_deg']:.3f}"])
    print(f"\nЗаписано: {args.out}, записей {len(rows)}")
    if not rows:
        return

    # 4. Отчет
    segs = sorted({r["seg"] for r in rows})
    if args.repeat:
        for s in segs:
            part = [r for r in rows if r["seg"] == s]
            if len(part) >= 2:
                spread_print(f"Повторяемость, кусок {s}, сырая система", np.array([r["raw"] for r in part]))
        rel = [r["rel"] for r in rows if r["rel"] is not None]
        if len(rel) >= 2:
            spread_print("Повторяемость, все записи, относительно станции", np.array(rel))
        return

    for s in segs:
        part = [r for r in rows if r["seg"] == s]
        fit_and_print(f"Кусок {s}, сырая система" if len(segs) > 1 else "Сырая система", part, "raw")
    if len(segs) > 1:
        fit_and_print("Все точки, относительно станции", rows, "rel")
    # повторы без снятия - стабильность во времени
    for r in rows:
        if "#" in r["name"]:
            first = next(x for x in rows if x["label"] == r["label"])
            d = np.linalg.norm(r["raw"] - first["raw"])
            same = "" if first["seg"] == r["seg"] else " (другой кусок!)"
            print(f"Повтор {r['name']}: отличие от первой записи {d:.2f} мм{same}")


if __name__ == "__main__":
    main()
