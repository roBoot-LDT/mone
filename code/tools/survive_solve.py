"""Своя калибровка станций и расчет поз трекера из сырых углов (запись libsurvive --record).

Нужны numpy и scipy:  C:\\survive\\Scripts\\pip install scipy
Запись:   python survive_pose.py --seconds 300 --gss-desired-coverage -1 --record raw.rec
Расчет:   python survive_solve.py raw.rec --points 0_0,150_0,150_200,0_200,50_100,100_50,0_0_r

--points  имена первых неподвижных положений на плите (по порядку записи), только для проверки:
          размеры плиты в расчет не входят. Остальные положения нужны для калибровки станций.
Что делает:
  1. берет из записи модель трекера и паспорта станций (OOTX, с проверкой CRC);
  2. находит участки, где трекер неподвижен, и медианный угол каждого датчика;
  3. совместно считает положение второй станции относительно первой и все позы трекера;
  4. отбрасывает лучи с невязкой больше --reject мрад и считает заново.
Координаты - в осях первой станции, точка трекера - центр его датчиков.
Модель станции 2.0 взята из libsurvive (survive_reproject_gen2.c).
"""
import argparse
import collections
import json
import struct
import zlib

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

STEP = 49.59                      # шаг плиты, мм (замер по миллиметровке)
FRAME = 443                       # длина кадра OOTX, бит
F6 = [-8.0108022e-06, 0.0028679863, 5.3685255e-06, 0.0076069798, 0, 0]


def read(path):
    cfg, sync, beams = None, collections.defaultdict(list), []
    with open(path, encoding="latin1", newline=None) as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            if p[2] == "CONFIG":
                cfg = json.loads(line.split("CONFIG", 1)[1])
            elif p[2] == "Y" and len(p) >= 6:
                sync[int(p[3])].append((int(p[4]), int(p[5])))
            elif p[2] == "B" and len(p) == 8:
                beams.append((float(p[0]), int(p[3]), int(p[4]), int(p[6]), float(p[7])))
    if cfg is None or not beams:
        raise SystemExit("В записи нет модели трекера или углов")
    return cfg, sync, np.array(beams)   # t, канал, датчик, плоскость, угол


def ootx(rows):
    """Паспорт станции: биты складываются по кадрам, поэтому пропуски не мешают."""
    tc = np.array([r[0] for r in rows], float)
    d = np.diff(tc)
    d[d < -2 ** 31] += 2 ** 32
    tc = np.r_[0, np.cumsum(d)]
    d = np.diff(tc)
    per = np.median(d[(d > 8e5) & (d < 1.1e6)])
    for _ in range(3):
        n = np.r_[0, np.cumsum(np.round(np.diff(tc) / per))]
        per = np.polyfit(n, tc, 1)[0]
    votes = np.zeros((FRAME, 2), int)
    for i, (_, b) in zip(n.astype(int), rows):
        votes[i % FRAME][b] += 1
    bits = np.where(votes[:, 1] > votes[:, 0], 1, 0)
    bits = np.r_[bits, bits]
    for s in range(FRAME):
        if bits[s:s + 17].any() or not bits[s + 17]:
            continue
        data = [b for i, b in enumerate(bits[s + 18:s + FRAME]) if i % 17 != 16]
        raw = bytes(int("".join(map(str, data[i:i + 8])), 2) for i in range(0, len(data) // 8 * 8, 8))
        size = struct.unpack("<H", raw[:2])[0]
        pad = size + (size & 1)
        if size != 43 or zlib.crc32(raw[2:2 + size]) != struct.unpack("<I", raw[2 + pad:6 + pad])[0]:
            continue
        g = struct.unpack("<HI4e2B2e3b4e2B4eH", raw[2:45])
        pairs = g[2:4], g[4:6], g[8:10], g[13:15], g[15:17], g[19:21], g[21:23]
        return f"{g[1]:08x}", np.array(pairs).T
    return None, None


def model(P, pl, fc):
    """Угол, при котором плоскость pl станции проходит точку P (оси станции)."""
    X, Y, Z = P[:, 0], P[:, 1], -P[:, 2]
    phase, tilt, curve, gibpha, gibmag, ogeepha, ogeemag = fc.T
    b = np.arctan2(Z, X)
    yd = tilt + np.where(pl == 1, -1, 1) * np.pi / 6
    a = np.clip(np.tan(yd) * Y / np.hypot(X, Z), -1, 1)
    s = np.arcsin(np.clip(Y / np.sqrt(X * X + Y * Y + Z * Z) / np.cos(yd), -1, 1))
    m, acc = np.full_like(s, F6[0]), np.zeros_like(s)
    for i in range(1, 6):
        acc = acc * s + m
        m = m * s + F6[i]
    c = np.sin(b - np.arcsin(a) + ogeepha) * ogeemag + curve
    o = np.arcsin(np.clip(a + m * c / (np.cos(yd) - acc * c * np.sin(yd)), -1, 1))
    return b - o + np.sin(b - o + gibpha) * gibmag - phase - np.pi / 2


def still(B, thr=1.5e-4, win=0.25, min_s=1.0):
    """Участки, где углы датчиков между соседними окнами не меняются."""
    def med(a, b):
        d = collections.defaultdict(list)
        for q in B[(B[:, 0] >= a) & (B[:, 0] < b)]:
            d[tuple(q[1:4])].append(q[4])
        return {k: np.median(v) for k, v in d.items()}
    T = np.arange(B[0, 0], B[-1, 0], win)
    M = [med(a, a + win) for a in T]
    ok = [False]
    for p, q in zip(M, M[1:]):
        dv = [abs(p[k] - q[k]) for k in p if k in q]
        ok.append(len(dv) > 2 and np.median(dv) < thr)
    out, i = [], 0
    while i < len(T):
        j = i
        while j < len(T) and ok[j]:
            j += 1
        if (j - i) * win >= min_s:
            cut = min(0.25, (j - i) * win / 10)
            out.append((T[i] + cut, T[j - 1] - cut))
        i = j + 1
    return out


def rigid(A, B):
    """Наложение точек B на A без изменения масштаба."""
    a, b = A - A.mean(0), B - B.mean(0)
    U, _, V = np.linalg.svd(b.T @ a)
    R = V.T @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ U.T
    return b @ R.T + A.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--points", default="", help="имена положений на плите через запятую: X_Y по меткам плиты")
    ap.add_argument("--reject", type=float, default=0.8, help="порог отбраковки луча, мрад")
    args = ap.parse_args()

    cfg, sync, B = read(args.rec)
    mp = np.array(cfg["lighthouse_config"]["modelPoints"])
    FC, ids = {}, {}
    for ch, rows in sync.items():
        if len(rows) < 1000:
            continue
        ids[ch], fc = ootx(rows)
        if fc is None:
            raise SystemExit(f"Канал {ch}: паспорт станции не прочитан, нужна запись длиннее")
        FC[ch] = fc
        print(f"Канал {ch}: станция {ids[ch]}, паспорт прочитан")
    if len(FC) != 2:
        raise SystemExit(f"Нужны две станции, найдено {len(FC)}")

    segs = still(B)
    counts = {ch: int((B[:, 1] == ch).sum()) for ch in FC}
    c1, c2 = sorted(FC, key=counts.get, reverse=True)     # первая - та, чьих лучей больше
    obs = []
    for i, (a, b) in enumerate(segs):
        m = B[(B[:, 0] >= a) & (B[:, 0] < b)]
        for key in sorted(set(map(tuple, m[:, 1:4]))):
            v = m[(m[:, 1:4] == key).all(1), 4]
            md = np.median(v)
            if key[0] in FC and len(v) >= 5 and 1.4826 * np.median(abs(v - md)) < 3e-4:
                obs.append((i, *key, md))
    O = np.array(obs)
    si, ch, se, pl = O[:, :4].astype(int).T
    ang, first, N = O[:, 4], ch == c1, len(segs)
    fc = np.where(first[:, None], FC[c1][pl], FC[c2][pl])
    print(f"Неподвижных положений: {N}, углов: {len(O)}")

    def pnp(mask):
        """Поза трекера в осях одной станции."""
        best = None
        for R0 in Ro.random(40, random_state=1):
            x0 = np.r_[R0.as_rotvec(), 0, 0, -2.2]
            s = least_squares(lambda x: (model(Ro.from_rotvec(x[:3]).apply(mp[se[mask]]) + x[3:],
                                               pl[mask], fc[mask]) - ang[mask]) * 1e3,
                              x0, loss="soft_l1", f_scale=.5, max_nfev=60)
            if s.x[5] < 0 and (best is None or s.cost < best.cost):
                best = s
        return None if best is None else best.x

    print("Ищу начальное приближение, около минуты...")
    P0, cand = [], []
    for i in range(N):
        a = pnp((si == i) & first)
        if a is None:
            raise SystemExit(f"Положение {i + 1}: поза не найдена")
        P0.append(a)
        m2 = (si == i) & ~first
        b = pnp(m2) if m2.sum() >= 8 else None
        if b is not None:
            R = Ro.from_rotvec(b[:3]) * Ro.from_rotvec(a[:3]).inv()
            cand.append(np.r_[R.as_rotvec(), b[3:] - R.apply(a[3:])])
    P0 = np.array(P0)

    def resid(x):
        L, P = x[:6], x[6:].reshape(-1, 6)
        w = Ro.from_rotvec(P[si, :3]).apply(mp[se]) + P[si, 3:]
        w2 = Ro.from_rotvec(L[:3]).apply(w) + L[3:]
        return (model(np.where(first[:, None], w, w2), pl, fc) - ang) * 1e3

    def solve(x0, keep, nf=200):
        return least_squares(lambda x: resid(x)[keep], x0, loss="soft_l1", f_scale=.15,
                             max_nfev=nf, x_scale="jac")

    every = np.ones(len(O), bool)
    s = min((solve(np.r_[c, P0.ravel()], every, 40) for c in cand), key=lambda r: r.cost)
    s = solve(s.x, every)
    for _ in range(3):
        keep = abs(resid(s.x)) < args.reject
        s = solve(s.x, keep)
    r = resid(s.x)
    for c in (c1, c2):
        m = ch == c
        print(f"Станция {ids[c]}: углов {m.sum()}, отброшено {(m & ~keep).sum()}, "
              f"невязка {np.sqrt((r[m & keep] ** 2).mean()):.2f} мрад")
    print(f"Расстояние между станциями: {np.linalg.norm(s.x[3:6]):.3f} м")

    P = s.x[6:].reshape(-1, 6)
    pts = np.array([Ro.from_rotvec(p[:3]).apply(mp.mean(0)) + p[3:] for p in P]) * 1e3
    names = [n for n in args.points.split(",") if n]
    if len(names) > N:
        raise SystemExit(f"Точек плиты {len(names)}, а неподвижных положений {N}")
    print("\nПоложения, мм (оси первой станции):")
    for i, (seg, p) in enumerate(zip(segs, pts)):
        print(f"  {names[i] if i < len(names) else '-':8} {seg[0]:6.1f}-{seg[1]:5.1f} с  "
              f"{p[0]:9.2f} {p[1]:9.2f} {p[2]:9.2f}")
    if len(names) >= 3:
        true = np.array([[*(int(v) / 50 * STEP for v in n.split("_")[:2]), 0] for n in names])
        e = rigid(true, pts[:len(names)]) - true
        plan = np.hypot(e[:, 0], e[:, 1])
        print("\nОшибка на плите после наложения, мм (X, Y, в плане):")
        for n, q, h in zip(names, e, plan):
            print(f"  {n:8} {q[0]:6.2f} {q[1]:6.2f} {h:6.2f}")
        print(f"В плане: средняя {plan.mean():.2f}, макс {plan.max():.2f}")


if __name__ == "__main__":
    main()
