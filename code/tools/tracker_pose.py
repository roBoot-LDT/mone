"""Координаты Vive Tracker из SteamVR: вывод, запись в CSV, итоговая статистика.

Нужен запущенный SteamVR (можно без шлема, null-драйвер). Ставится: pip install openvr numpy
Запуск:
    python tools/tracker_pose.py                                  вывод 10 раз в секунду до Ctrl+C
    python tools/tracker_pose.py --seconds 60 --csv static.csv    60 с с записью в файл
    python tools/tracker_pose.py --station                        координаты относительно станции

Система координат по умолчанию - сырая система Lighthouse в SteamVR
(TrackingUniverseRawAndUncalibrated). Флаг --station - положение трекера относительно станции
с меньшим серийным номером (для сравнения; преимущество не доказано). В CSV пишутся обе.

В конце печатается статистика по выбранной системе: среднее, σ по осям, шум 3D, уход (мм/мин).
Правила по замерам 09.12: после установки или сдвига станций ждать не менее 5 мин;
после потери трекинга возможен скачок позиции около 3 мм.
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import openvr

RESULT = {
    openvr.TrackingResult_Running_OK: "OK",
    openvr.TrackingResult_Running_OutOfRange: "вне зоны",
    openvr.TrackingResult_Calibrating_InProgress: "калибровка",
    openvr.TrackingResult_Calibrating_OutOfRange: "калибровка, вне зоны",
    openvr.TrackingResult_Uninitialized: "не инициализирован",
}


def devices_of(vrsys, cls) -> list[int]:
    return [i for i in range(openvr.k_unMaxTrackedDeviceCount) if vrsys.getTrackedDeviceClass(i) == cls]


def serial(vrsys, i: int) -> str:
    return vrsys.getStringTrackedDeviceProperty(i, openvr.Prop_SerialNumber_String)


def to_matrix(m34) -> np.ndarray:
    """Матрица 3x4 OpenVR -> 4x4, перевод в мм."""
    T = np.eye(4)
    for r in range(3):
        for c in range(3):
            T[r, c] = m34[r][c]
        T[r, 3] = m34[r][3] * 1000.0
    return T


def summary(t: np.ndarray, xyz: np.ndarray) -> str:
    if len(xyz) < 2:
        return "Мало данных для статистики."
    m = xyz.mean(axis=0)
    sd = xyz.std(axis=0, ddof=1)
    r = np.linalg.norm(xyz - m, axis=1)
    slope = np.array([np.polyfit(t, xyz[:, k], 1)[0] for k in range(3)])  # мм/с
    return "\n".join([
        f"Замеров со статусом OK: {len(xyz)} за {t[-1] - t[0]:.1f} с",
        f"Среднее, мм:   X {m[0]:.2f}   Y {m[1]:.2f}   Z {m[2]:.2f}",
        f"σ, мм:         X {sd[0]:.2f}   Y {sd[1]:.2f}   Z {sd[2]:.2f}",
        f"Шум 3D, мм:    среднее {np.sqrt((r ** 2).mean()):.2f}   95% {np.percentile(r, 95):.2f}   макс {r.max():.2f}",
        f"Уход, мм/мин:  {np.linalg.norm(slope) * 60:.2f}",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=10.0, help="частота опроса")
    ap.add_argument("--seconds", type=float, default=0, help="длительность, 0 - до Ctrl+C")
    ap.add_argument("--csv", help="файл для записи")
    ap.add_argument("--station", action="store_true", help="координаты относительно станции")
    ap.add_argument("--quiet", action="store_true", help="не печатать каждую строку")
    args = ap.parse_args()

    openvr.init(openvr.VRApplication_Other)
    vrsys = openvr.VRSystem()
    writer = f = None
    ts, pts = [], []
    try:
        stations = sorted(devices_of(vrsys, openvr.TrackedDeviceClass_TrackingReference),
                          key=lambda i: serial(vrsys, i))
        trackers = devices_of(vrsys, openvr.TrackedDeviceClass_GenericTracker)
        print(f"Станций: {len(stations)} ({', '.join(serial(vrsys, i) for i in stations)})")
        if not trackers:
            print("Трекер не найден. Проверь, что он включен и сопряжен в SteamVR.")
            return
        if args.station and not stations:
            print("Станции не найдены - вывод в сырой системе.")
            args.station = False
        tr = trackers[0]
        base = stations[0] if stations else None
        frame = f"станция {serial(vrsys, base)}" if args.station else "сырая SteamVR"
        print(f"Трекер: {serial(vrsys, tr)}. Система координат: {frame}. Ctrl+C - стоп.")

        if args.csv:
            f = open(args.csv, "w", newline="", encoding="utf-8")
            writer = csv.writer(f)
            writer.writerow(["t_s", "x_mm", "y_mm", "z_mm", "st_x_mm", "st_y_mm", "st_z_mm", "status"])
        if not args.quiet:
            print("   t, с      X, мм      Y, мм      Z, мм    статус")

        t0 = time.monotonic()
        while True:
            t = time.monotonic() - t0
            if args.seconds and t >= args.seconds:
                break
            poses = vrsys.getDeviceToAbsoluteTrackingPose(
                openvr.TrackingUniverseRawAndUncalibrated, 0, openvr.k_unMaxTrackedDeviceCount)
            p = poses[tr]
            T_tr = to_matrix(p.mDeviceToAbsoluteTracking)
            raw = T_tr[:3, 3]
            ok = p.bPoseIsValid and p.eTrackingResult == openvr.TrackingResult_Running_OK
            status = RESULT.get(p.eTrackingResult, str(p.eTrackingResult))
            if not p.bPoseIsValid:
                status += " (поза недостоверна)"

            st = np.full(3, np.nan)
            if base is not None and poses[base].bPoseIsValid:
                st = (np.linalg.inv(to_matrix(poses[base].mDeviceToAbsoluteTracking)) @ T_tr)[:3, 3]
            xyz = st if args.station else raw
            if args.station and np.isnan(st).any():
                ok = False

            if writer:
                writer.writerow([f"{t:.3f}", *(f"{v:.2f}" for v in raw), *(f"{v:.2f}" for v in st), status])
            if ok:
                ts.append(t)
                pts.append(xyz)
            if not args.quiet:
                print(f"{t:7.1f}  {xyz[0]:9.1f}  {xyz[1]:9.1f}  {xyz[2]:9.1f}    {status}")
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        pass
    finally:
        openvr.shutdown()
        if f:
            f.close()
            print(f"Записано: {args.csv}")
    print("\n" + summary(np.array(ts), np.array(pts)))


if __name__ == "__main__":
    main()
