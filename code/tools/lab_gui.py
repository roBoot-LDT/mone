"""Стенд опытов с Vive Tracker на координатной плите: окно вместо ручного ввода (ПИ-04 и далее).

Что умеет:
- состояние станций и трекера, шум 3D и σ по осям в реальном времени (окно 5 с);
- графики X/Y/Z (отклонение от среднего) и шума за последние 30 с;
- плита кликом: выбор точки (узел левого штифта), отметки сделанных точек;
- контроль шума, запись точки, режим повторяемости посадки, отмена последней записи;
- проверки как в grid_test.py: сдвиг станций (новый кусок), расстояние до предыдущей точки;
- отчет: подгонка Т-12 по кускам, ошибка в плане; после отчета - живая позиция трекера на плите;
- CSV и параметры опыта (геометрия станций, заметки) сохраняются после каждой записи
  в 40 Испытания/Протоколы/<опыт>/.

Нужен запущенный SteamVR. pip install openvr numpy PySide6 pyqtgraph
Запуск из папки code:  python tools/lab_gui.py          (темная тема)
                       python tools/lab_gui.py --light  (светлая тема)
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import openvr
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from grid_test import max_shift, noise_stats, serial, to_matrix  # noqa: E402
from mone.binding.axes import bind_to_axes, format_report  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROTOCOLS = REPO / "40 Испытания" / "Протоколы"
HZ = 20
WINDOW_S = 30        # длина графиков
NOISE_WIN_S = 5      # окно шума в строке состояния
NODES_X = (0, 50, 100, 150)            # левый штифт: правый в X + 50
NODES_Y = (0, 50, 100, 150, 200)
# палитра в стиле iOS (системные цвета Apple). По умолчанию темная тема, светлая - флаг --light
DARK = "--light" not in sys.argv
if DARK:
    GREEN, YELLOW, RED, GREY = "#30D158", "#FF9F0A", "#FF453A", "#8E8E93"
    BG, PANEL, BORDER, TEXT, MUTED, ACCENT = "#000000", "#1C1C1E", "#38383A", "#FFFFFF", "#8E8E93", "#0A84FF"
    PURPLE = "#BF5AF2"
    FILL, FILL_HOVER, FILL_PRESS = "#2C2C2E", "#3A3A3C", "#48484A"     # серые кнопки и поля
    NODE_EMPTY, NODE_PEN, HOLE = "#2C2C2E", "#545458", "#48484A"
    LOG_BG, LOG_TEXT, SHADOW = "#141416", "#D1D1D6", 0
    TINT = {GREEN: ("#0F2E18", "#30D158"), YELLOW: ("#33240A", "#FF9F0A"),
            RED: ("#3A1513", "#FF6961"), GREY: ("#2C2C2E", "#AEAEB2")}
else:
    GREEN, YELLOW, RED, GREY = "#34C759", "#FF9500", "#FF3B30", "#8E8E93"
    BG, PANEL, BORDER, TEXT, MUTED, ACCENT = "#F2F2F7", "#FFFFFF", "#E5E5EA", "#1C1C1E", "#8E8E93", "#007AFF"
    PURPLE = "#AF52DE"
    FILL, FILL_HOVER, FILL_PRESS = "#E9E9EE", "#E0E0E6", "#D6D6DC"
    NODE_EMPTY, NODE_PEN, HOLE = "#FFFFFF", "#C7C7CC", "#D1D1D6"
    LOG_BG, LOG_TEXT, SHADOW = "#FAFAFC", "#3A3A3C", 22
    TINT = {GREEN: ("#E3F7E8", "#248A3D"), YELLOW: ("#FFF1DE", "#C93400"),
            RED: ("#FFE5E3", "#D70015"), GREY: ("#EFEFF4", "#6C6C70")}   # фон плашки, цвет текста
FONT = '"SF Pro Text", "SF Pro Display", "-apple-system", "Segoe UI Variable Text", "Segoe UI", sans-serif'

STYLE = f"""
QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-family: {FONT}; font-size: 13px; }}
QFrame#card {{ background: {PANEL}; border: none; border-radius: 14px; }}
QLabel, QCheckBox {{ background: transparent; }}
QLabel#title {{ font-size: 30px; font-weight: 700; letter-spacing: -0.5px; }}
QLabel#subtitle {{ color: {MUTED}; font-size: 13px; }}
QLabel#cap {{ color: {MUTED}; font-size: 12px; font-weight: 600; }}
QLabel#big {{ font-size: 32px; font-weight: 700; letter-spacing: -0.5px; }}
QLabel#pill {{ border-radius: 13px; padding: 5px 12px; font-weight: 600; font-size: 12px; }}
QLabel#phase {{ color: {MUTED}; font-size: 12px; }}
QLineEdit, QDoubleSpinBox {{ background: {FILL}; color: {TEXT}; border: 1px solid transparent; border-radius: 9px;
                             padding: 6px 10px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QDoubleSpinBox:focus {{ border: 1px solid {ACCENT}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0px; border: none; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border: 1.5px solid {NODE_PEN}; border-radius: 9px; background: {PANEL}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QPushButton {{ background: {FILL}; color: {TEXT}; border: none; border-radius: 19px; padding: 9px 20px;
               font-weight: 600; font-size: 13px; }}
QPushButton:hover {{ background: {FILL_HOVER}; }}
QPushButton:pressed {{ background: {FILL_PRESS}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; }}
QPushButton#primary:hover {{ background: #409CFF; }}
QPushButton#primary:pressed {{ background: #0062CC; }}
QPushButton#good {{ background: {TINT[GREEN][0]}; color: {TINT[GREEN][1]}; }}
QPushButton#good:hover {{ background: {FILL_HOVER}; }}
QProgressBar {{ background: {FILL}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QPlainTextEdit {{ background: {LOG_BG}; border: none; border-radius: 10px; padding: 6px;
                  font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 12px; color: {LOG_TEXT}; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {NODE_PEN}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QMessageBox {{ background: {PANEL}; }}
"""


def card() -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
    f = QtWidgets.QFrame(objectName="card")
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(16, 12, 16, 14)
    lay.setSpacing(6)
    if SHADOW:
        sh = QtWidgets.QGraphicsDropShadowEffect(blurRadius=18, xOffset=0, yOffset=1)
        sh.setColor(QtGui.QColor(0, 0, 0, SHADOW))
        f.setGraphicsEffect(sh)
    return f, lay


def cap(text: str) -> QtWidgets.QLabel:
    return QtWidgets.QLabel(text, objectName="cap")


def set_pill(lbl: QtWidgets.QLabel, color: str, text: str):
    bg, fg = TINT[color]
    lbl.setText(f'<span style="color:{color}">●</span>&nbsp;{text}')
    lbl.setStyleSheet(f"background:{bg}; color:{fg};")


class Lab(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MONE - стенд опытов Lighthouse")
        self.resize(1440, 940)

        openvr.init(openvr.VRApplication_Other)
        self.vr = openvr.VRSystem()
        cls = self.vr.getTrackedDeviceClass
        n = openvr.k_unMaxTrackedDeviceCount
        trackers = [i for i in range(n) if cls(i) == openvr.TrackedDeviceClass_GenericTracker]
        self.stations = sorted((i for i in range(n) if cls(i) == openvr.TrackedDeviceClass_TrackingReference),
                               key=lambda i: serial(self.vr, i))
        if not trackers:
            raise RuntimeError("Трекер не найден. Проверь, что он включен и сопряжен в SteamVR.")
        self.tr = trackers[0]

        # данные
        self.t0 = time.monotonic()
        self.buf = deque(maxlen=WINDOW_S * HZ)    # (t, xyz | None)
        self.st_now = [None] * len(self.stations)
        self.st_valid = [False] * len(self.stations)
        self.capture = None                       # list во время записи
        self.phase = None                         # None | "settle" | "record" | "check"
        self.phase_end = 0.0
        self.rows: list[dict] = []
        self.seg = 1
        self.st_ref = None
        self.st_start = None
        self.selected = None                      # (nx, ny)
        self.fit_T = None                         # Lighthouse -> плита после отчета
        self.noise_check = None

        self._build_ui()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(int(1000 / HZ))
        self.log(f"Трекер {serial(self.vr, self.tr)}, станций {len(self.stations)}: "
                 f"{', '.join(serial(self.vr, s) for s in self.stations)}")
        self.log("Перед опытом: после перестановки станций сбрось базу SteamVR (lighthousedb.json -> .old), "
                 "поводи трекером 1-2 мин, подожди 5 мин, затем «Контроль шума».")

    # ---------- интерфейс ----------

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        # шапка: название, индикаторы, крупный шум
        head = QtWidgets.QHBoxLayout()
        titles = QtWidgets.QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(QtWidgets.QLabel("Стенд опытов", objectName="title"))
        titles.addWidget(QtWidgets.QLabel("MONE · Vive Tracker на координатной плите · SteamVR", objectName="subtitle"))
        head.addLayout(titles)
        head.addStretch(1)
        self.pills = []
        for s in self.stations:
            lb = QtWidgets.QLabel(objectName="pill")
            self.pills.append(lb)
            head.addWidget(lb)
        self.pill_tr = QtWidgets.QLabel(objectName="pill")
        self.pill_st = QtWidgets.QLabel(objectName="pill")
        head.addWidget(self.pill_tr)
        head.addWidget(self.pill_st)
        root.addLayout(head)

        stats = QtWidgets.QHBoxLayout()
        self.big_noise, self.big_sigma, self.big_rec = (QtWidgets.QLabel("-", objectName="big") for _ in range(3))
        self.hint = QtWidgets.QLabel("", objectName="subtitle")
        for title, w, sub in (("Шум 3D, окно 5 с", self.big_noise, None),
                              ("σ по осям X / Y / Z, мм", self.big_sigma, self.hint),
                              ("Опыт", self.big_rec, None)):
            c, lay = card()
            lay.addWidget(cap(title))
            lay.addWidget(w)
            if sub is not None:
                lay.addWidget(sub)
            stats.addWidget(c, 1)
        self.big_sigma.setStyleSheet("font-size:22px; font-weight:600")
        self.big_rec.setStyleSheet("font-size:20px; font-weight:600")
        stats.setSpacing(14)
        root.addLayout(stats)

        mid = QtWidgets.QHBoxLayout()
        mid.setSpacing(14)
        root.addLayout(mid, 3)

        # плита
        self.plate = pg.PlotWidget()
        self.plate.setAspectLocked(True)
        self.plate.setXRange(-25, 225, padding=0)
        self.plate.setYRange(-25, 225, padding=0)
        self.plate.showGrid(x=True, y=True, alpha=0.2)
        self.plate.setMenuEnabled(False)
        self.plate.setMouseEnabled(False, False)
        holes = [(x, y) for x in range(0, 201, 50) for y in range(0, 201, 50)]
        self.plate.addItem(pg.ScatterPlotItem([h[0] for h in holes], [h[1] for h in holes], size=8,
                                              brush=pg.mkBrush(HOLE), pen=None))
        self.nodes = pg.ScatterPlotItem(size=22, pen=pg.mkPen(NODE_PEN, width=1.5))
        self.nodes.sigClicked.connect(self.on_node)
        self.plate.addItem(self.nodes)
        self.sel_item = pg.ScatterPlotItem(size=34, pen=pg.mkPen(ACCENT, width=3), brush=None)
        self.plate.addItem(self.sel_item)
        self.live_item = pg.ScatterPlotItem(size=14, symbol="o", pen=pg.mkPen(PANEL, width=2), brush=pg.mkBrush(RED))
        self.plate.addItem(self.live_item)
        ticks = [[(v, str(v)) for v in range(0, 201, 50)]]
        self.plate.getAxis("bottom").setTicks(ticks)
        self.plate.getAxis("left").setTicks(ticks)
        self.plate.setLabel("bottom", "X, мм")
        self.plate.setLabel("left", "Y, мм")
        self.hover = pg.TextItem("", color=ACCENT, anchor=(0.5, 1.7))
        self.plate.addItem(self.hover)
        pc, pl = card()
        pl.addWidget(cap("Плита  ·  клик - точка (узел левого штифта)  ·  Пробел - запись"))
        pl.addWidget(self.plate)
        mid.addWidget(pc, 1)

        # графики
        gc, plots = card()
        self.p_xyz = pg.PlotWidget()
        self.c_xyz = [self.p_xyz.plot(pen=pg.mkPen(c, width=1.8), name=n)
                      for c, n in ((RED, "X"), (GREEN, "Y"), (ACCENT, "Z"))]
        self.p_noise = pg.PlotWidget()
        pc_ = QtGui.QColor(PURPLE)
        self.c_noise = self.p_noise.plot(pen=pg.mkPen(PURPLE, width=2),
                                         fillLevel=0, brush=pg.mkBrush(pc_.red(), pc_.green(), pc_.blue(), 40))
        self.p_noise.addItem(pg.InfiniteLine(pos=0.5, angle=0, pen=pg.mkPen(GREEN, style=QtCore.Qt.DashLine)))
        self.noise_hist = deque(maxlen=WINDOW_S * HZ)
        self.f_zoom = QtWidgets.QCheckBox("масштаб ±3 мм")
        self.f_zoom.setChecked(True)
        self.f_zoom.toggled.connect(self.apply_zoom)
        top = QtWidgets.QHBoxLayout()
        lg = QtWidgets.QLabel(f'<span style="color:{RED}">●</span> X&nbsp;&nbsp;&nbsp;<span style="color:{GREEN}">●</span> Y'
                              f'&nbsp;&nbsp;&nbsp;<span style="color:{ACCENT}">●</span> Z')
        top.addWidget(cap("Отклонение от среднего за 5 с, мм"))
        top.addSpacing(10)
        top.addWidget(lg)
        top.addStretch(1)
        top.addWidget(self.f_zoom)
        plots.addLayout(top)
        plots.addWidget(self.p_xyz, 1)
        plots.addWidget(cap("Шум 3D  ·  окно 5 с, мм  ·  пунктир - порог 0,5"))
        plots.addWidget(self.p_noise, 1)
        mid.addWidget(gc, 1)
        for pw in (self.p_xyz, self.p_noise, self.plate):
            pw.showGrid(x=True, y=True, alpha=0.25)
            for ax in ("left", "bottom"):
                pw.getAxis(ax).setPen(pg.mkPen(BORDER))
                pw.getAxis(ax).setTextPen(pg.mkPen(MUTED))
            pw.getPlotItem().getViewBox().setBorder(None)
        self.apply_zoom(True)

        # параметры опыта
        fc, fl = card()
        fl.addWidget(cap("Параметры опыта"))
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(8)
        fl.addLayout(form)
        root.addWidget(fc)
        self.f_name = QtWidgets.QLineEdit("ПИ-04")
        self.f_pitch = QtWidgets.QDoubleSpinBox(decimals=2, minimum=40, maximum=60, value=49.59, suffix=" мм")
        self.f_base = QtWidgets.QLineEdit()
        self.f_height = QtWidgets.QLineEdit()
        self.f_dist = QtWidgets.QLineEdit()
        self.f_notes = QtWidgets.QLineEdit()
        for w, ph in ((self.f_base, "база, мм"), (self.f_height, "высота, мм"),
                      (self.f_dist, "до плиты, мм"), (self.f_notes, "заметки: свет, кто где стоял...")):
            w.setPlaceholderText(ph)
        self.f_settle = QtWidgets.QDoubleSpinBox(decimals=0, minimum=0, maximum=30, value=3, suffix=" с")
        self.f_rec = QtWidgets.QDoubleSpinBox(decimals=0, minimum=1, maximum=60, value=5, suffix=" с")
        self.f_repeat = QtWidgets.QCheckBox("Повторяемость (снимать каретку перед каждой записью)")
        cells = [("Опыт", self.f_name), ("Шаг плиты", self.f_pitch), ("Станции: база", self.f_base),
                 ("высота", self.f_height), ("до плиты", self.f_dist), ("Пауза", self.f_settle),
                 ("Запись", self.f_rec)]
        for i, (lab, w) in enumerate(cells):
            form.addWidget(QtWidgets.QLabel(lab), 0, 2 * i)
            form.addWidget(w, 0, 2 * i + 1)
        form.addWidget(QtWidgets.QLabel("Заметки"), 1, 0)
        form.addWidget(self.f_notes, 1, 1, 1, 9)
        form.addWidget(self.f_repeat, 1, 10, 1, 4)

        # кнопки
        btns = QtWidgets.QHBoxLayout()
        root.addLayout(btns)
        self.b_check = QtWidgets.QPushButton("Контроль шума (20 с)")
        self.b_rec = QtWidgets.QPushButton("Записать точку  [Пробел]")
        self.b_undo = QtWidgets.QPushButton("Отменить последнюю")
        self.b_report = QtWidgets.QPushButton("Отчет")
        self.b_new = QtWidgets.QPushButton("Новый опыт")
        for b in (self.b_check, self.b_rec, self.b_undo, self.b_report, self.b_new):
            b.setMinimumHeight(38)
            b.setCursor(QtCore.Qt.PointingHandCursor)
            btns.addWidget(b)
        self.b_rec.setObjectName("primary")
        self.b_check.setObjectName("good")
        self.progress = QtWidgets.QProgressBar(textVisible=False)
        self.phase_lbl = QtWidgets.QLabel("Готово к записи", objectName="phase")
        pv = QtWidgets.QVBoxLayout()
        pv.setSpacing(4)
        pv.addWidget(self.phase_lbl)
        pv.addWidget(self.progress)
        btns.addSpacing(10)
        btns.addLayout(pv, 1)
        self.b_check.clicked.connect(self.start_check)
        self.b_rec.clicked.connect(self.start_record)
        self.b_undo.clicked.connect(self.undo)
        self.b_report.clicked.connect(self.report)
        self.b_new.clicked.connect(self.new_experiment)
        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.space_pressed)

        # журнал
        self.logw = QtWidgets.QPlainTextEdit(readOnly=True)
        self.logw.setMaximumBlockCount(2000)
        self.logw.setMinimumHeight(110)
        self.logw.setMaximumHeight(170)
        lc, ll = card()
        ll.addWidget(cap("Журнал"))
        ll.addWidget(self.logw)
        root.addWidget(lc)
        self.redraw_plate()

    def apply_zoom(self, on: bool):
        if on:
            self.p_xyz.setYRange(-3, 3)
            self.p_noise.setYRange(0, 3)
        else:
            self.p_xyz.enableAutoRange(axis="y")
            self.p_noise.enableAutoRange(axis="y")

    def log(self, text: str):
        self.logw.appendPlainText(f"{datetime.now():%H:%M:%S}  {text}")

    # ---------- опрос SteamVR ----------

    def poll(self):
        poses = self.vr.getDeviceToAbsoluteTrackingPose(
            openvr.TrackingUniverseRawAndUncalibrated, 0, openvr.k_unMaxTrackedDeviceCount)
        for k, s in enumerate(self.stations):
            self.st_valid[k] = bool(poses[s].bPoseIsValid)
            if poses[s].bPoseIsValid:
                self.st_now[k] = to_matrix(poses[s].mDeviceToAbsoluteTracking)
        p = poses[self.tr]
        ok = p.bPoseIsValid and p.eTrackingResult == openvr.TrackingResult_Running_OK
        t = time.monotonic() - self.t0
        xyz = rel = None
        if ok:
            T = to_matrix(p.mDeviceToAbsoluteTracking)
            xyz = T[:3, 3].copy()
            if self.st_now and self.st_now[0] is not None:
                rel = (np.linalg.inv(self.st_now[0]) @ T)[:3, 3]
        self.buf.append((t, xyz))
        if self.capture is not None and self.phase in ("record", "check"):
            self.capture.append((xyz, rel))
        self.update_status(ok)
        self.update_plots()
        self.step_phase()

    def window_points(self, seconds: float) -> np.ndarray:
        t_now = self.buf[-1][0] if self.buf else 0
        pts = [x for t, x in self.buf if x is not None and t >= t_now - seconds]
        return np.array(pts)

    def update_status(self, ok: bool):
        for k, s in enumerate(self.stations):
            set_pill(self.pills[k], GREEN if self.st_valid[k] else RED, f"Станция …{serial(self.vr, s)[-4:]}")
        set_pill(self.pill_tr, GREEN if ok else RED, "Трекер" if ok else "Трекер: нет трекинга")
        shifted = False
        if self.st_ref is not None:
            d_mm, d_deg = max_shift(self.st_ref, self.st_now)
            shifted = d_mm > 1.0 or d_deg > 0.05
        set_pill(self.pill_st, RED if shifted else GREEN,
                 "Станции сдвинулись!" if shifted else "Станции на месте")
        pts = self.window_points(NOISE_WIN_S)
        if len(pts) >= 10:
            rms = noise_stats(pts)[0]
            sd = pts.std(axis=0, ddof=1)
            self.noise_hist.append(rms)
            col = GREEN if rms <= 0.5 else YELLOW if rms <= 1.5 else RED
            self.big_noise.setText(f"{rms:.2f} мм")
            self.big_noise.setStyleSheet(f"color:{TINT[col][1]}")
            self.big_sigma.setText(f"{sd[0]:.2f} / {sd[1]:.2f} / {sd[2]:.2f}")
            one = sd.max() > 5 * max(sd.min(), 0.05) and 0.5 < rms < 10
            self.hint.setText("шум по одной оси - похоже, работает одна станция" if one else
                              "порог для опыта - 0,5 мм" if rms > 0.5 else "годно для опыта")
            self.hint.setStyleSheet(f"color:{TINT[YELLOW][1] if one else MUTED}")
        else:
            self.noise_hist.append(np.nan)
            self.big_noise.setText("-")
            self.big_noise.setStyleSheet(f"color:{MUTED}")
        done = len({r['label'] for r in self.rows})
        self.big_rec.setText(f"{self.f_name.text()} · кусок {self.seg} · записей {len(self.rows)} · точек {done}")

    def update_plots(self):
        if len(self.buf) < 2:
            return
        data = [(t, x) for t, x in self.buf if x is not None]
        if len(data) >= 2:
            t = np.array([d[0] for d in data])
            x = np.array([d[1] for d in data])
            x = x - x[t >= t[-1] - NOISE_WIN_S].mean(axis=0)   # от среднего за последние 5 с
            for k in range(3):
                self.c_xyz[k].setData(t, x[:, k])
            if self.fit_T is not None:
                q = self.fit_T.apply(data[-1][1])[0]
                k_p = self.f_pitch.value() / 50.0
                # центр трекера = (nx + 25) * k; на плите рисуем узел левого штифта
                self.live_item.setData([q[0] / k_p - 25], [q[1] / k_p])
        tn = np.array([t for t, _ in self.buf][-len(self.noise_hist):])
        self.c_noise.setData(tn, np.array(self.noise_hist), connect="finite")

    # ---------- плита ----------

    def redraw_plate(self):
        done = {}
        for r in self.rows:
            done[r["label"]] = r.get("warn", False) or done.get(r["label"], False)
        spots = []
        for x in NODES_X:
            for y in NODES_Y:
                lab = f"{x},{y}"
                if lab in done:
                    brush = pg.mkBrush(YELLOW if done[lab] else GREEN)
                else:
                    brush = pg.mkBrush(NODE_EMPTY)
                spots.append({"pos": (x, y), "data": (x, y), "brush": brush})
        self.nodes.setData(spots)
        if self.selected:
            self.sel_item.setData([self.selected[0]], [self.selected[1]])
            self.hover.setText(f"{self.selected[0]},{self.selected[1]}")
            self.hover.setPos(*self.selected)
        else:
            self.sel_item.setData([], [])
            self.hover.setText("")

    def on_node(self, _item, points, *_):
        if not len(points) or self.phase:
            return
        self.selected = tuple(points[0].data())
        self.redraw_plate()
        self.log(f"Выбрана точка {self.selected[0]},{self.selected[1]} - поставь каретку, убери руки, Пробел")

    # ---------- запись ----------

    def start_check(self):
        if self.phase:
            return
        self.capture = []
        self.phase, self.phase_end = "check", time.monotonic() + 20
        self.phase_lbl.setText("Контроль шума: отойди от плиты")
        self.log("Контроль шума 20 с...")

    def space_pressed(self):
        fw = QtWidgets.QApplication.focusWidget()
        if isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)):
            if isinstance(fw, QtWidgets.QLineEdit):
                fw.insert(" ")   # пробел в поле ввода - это пробел, а не запись
            return
        self.start_record()

    def start_record(self):
        if self.phase:
            return
        if not self.selected:
            QtWidgets.QMessageBox.information(self, "Точка", "Сначала выбери точку на плите.")
            return
        self.capture = None
        self.phase, self.phase_end = "settle", time.monotonic() + self.f_settle.value()
        self.phase_lbl.setText("Пауза: убери руки")

    def step_phase(self):
        if not self.phase:
            self.progress.setValue(0)
            self.phase_lbl.setText("Готово к записи")
            return
        now = time.monotonic()
        total = {"settle": self.f_settle.value(), "record": self.f_rec.value(), "check": 20}[self.phase]
        left = max(self.phase_end - now, 0)
        self.progress.setValue(int(100 * (1 - left / max(total, 1e-6))))
        if left > 0:
            return
        if self.phase == "settle":
            self.capture = []
            self.phase, self.phase_end = "record", now + self.f_rec.value()
            self.phase_lbl.setText("Запись: не двигаться")
        elif self.phase == "record":
            self.phase = None
            self.finish_record()
        elif self.phase == "check":
            self.phase = None
            self.finish_check()

    def finish_check(self):
        pts = np.array([x for x, _ in self.capture if x is not None])
        bad = sum(1 for x, _ in self.capture if x is None)
        self.capture = None
        if len(pts) < 10:
            self.log("Контроль шума: трекинга нет.")
            return
        rms, p95, mx = noise_stats(pts)
        sd = pts.std(axis=0, ddof=1)
        self.noise_check = dict(rms=rms, p95=p95, max=mx, sx=sd[0], sy=sd[1], sz=sd[2], bad=bad)
        verdict = "годно" if rms <= 0.5 else "ВЫШЕ ПОРОГА 0,5 мм - проверь станции (закрой по очереди)"
        self.log(f"Контроль шума: {rms:.2f} мм, 95% {p95:.2f}, макс {mx:.2f}, σ {sd[0]:.2f}/{sd[1]:.2f}/{sd[2]:.2f}, "
                 f"сбоев {bad} - {verdict}")
        if self.st_ref is None:
            self.st_ref = list(self.st_now)
            self.st_start = list(self.st_now)
        self.save()

    def finish_record(self):
        cap, self.capture = self.capture, None
        raw = np.array([x for x, _ in cap if x is not None])
        rel = np.array([r for x, r in cap if x is not None and r is not None])
        bad = sum(1 for x, _ in cap if x is None)
        if len(raw) < 5 or bad:
            self.log(f"Плохая запись: OK {len(raw)}, сбоев {bad}. Повтори точку.")
            return
        if self.st_ref is None:
            self.st_ref = list(self.st_now)
            self.st_start = list(self.st_now)
        d_mm, d_deg = max_shift(self.st_ref, self.st_now)
        if d_mm > 1.0 or d_deg > 0.05:
            self.seg += 1
            self.st_ref = list(self.st_now)
            self.log(f"!!! Станции сдвинулись: {d_mm:.1f} мм / {d_deg:.2f}°. Начат кусок {self.seg}.")
        s_mm, s_deg = max_shift(self.st_start, self.st_now)

        nx, ny = self.selected
        lab = f"{nx},{ny}"
        k = self.f_pitch.value() / 50.0
        ref = ((nx + 25.0) * k, ny * k)
        n_same = sum(1 for r in self.rows if r["label"] == lab)
        name = lab if n_same == 0 else f"{lab}#{n_same + 1}"
        m = raw.mean(axis=0)
        row = dict(name=name, label=lab, seg=self.seg, ref=ref, raw=m,
                   rel=rel.mean(axis=0) if len(rel) else None, noise=noise_stats(raw)[0], n=len(raw),
                   st_mm=s_mm, st_deg=s_deg, warn=False, time=datetime.now().strftime("%H:%M:%S"))
        msg = f"{name}: шум {row['noise']:.2f} мм, замеров {len(raw)}, кусок {self.seg}"

        prev = next((r for r in reversed(self.rows) if r["seg"] == self.seg), None)
        if prev is not None:
            d_lh = float(np.linalg.norm(m - prev["raw"]))
            d_pl = float(np.hypot(ref[0] - prev["ref"][0], ref[1] - prev["ref"][1]))
            msg += f", до {prev['name']}: {d_lh:.1f} мм (по плите {d_pl:.1f})"
            if abs(d_lh - d_pl) > 3.0:
                row["warn"] = True
                ans = QtWidgets.QMessageBox.question(
                    self, "Расхождение",
                    f"{msg}\n\nРасхождение {d_lh - d_pl:+.1f} мм > 3 мм: неверная точка, каретка села "
                    f"не до конца или трекер шатается.\n\nОставить запись?")
                if ans != QtWidgets.QMessageBox.Yes:
                    self.log(msg + " - УДАЛЕНО")
                    return
                msg += " - РАСХОЖДЕНИЕ, оставлено"
        self.rows.append(row)
        self.log(msg)
        if self.f_repeat.isChecked():
            same = [r["raw"] for r in self.rows if r["label"] == lab and r["seg"] == self.seg]
            if len(same) >= 2:
                pts = np.array(same)
                r = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
                self.log(f"   повторяемость {lab}: записей {len(same)}, СКО {np.sqrt((r ** 2).mean()):.2f} мм, "
                         f"макс {r.max():.2f} мм")
            self.log("   сними каретку, поставь снова, убери руки, Пробел")
        self.redraw_plate()
        self.save()

    def undo(self):
        if self.phase or not self.rows:
            return
        r = self.rows.pop()
        self.log(f"Отменена запись {r['name']}")
        self.redraw_plate()
        self.save()

    # ---------- отчет и файлы ----------

    def folder(self) -> Path:
        base = PROTOCOLS if PROTOCOLS.exists() else Path.cwd()
        d = base / self.f_name.text().strip()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self):
        d = self.folder()
        name = self.f_name.text().strip()
        with open(d / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["name", "segment", "ref_x_mm", "ref_y_mm", "lh_x_mm", "lh_y_mm", "lh_z_mm",
                        "st_x_mm", "st_y_mm", "st_z_mm", "noise_mm", "n", "station_shift_mm",
                        "station_shift_deg", "step_warning", "time"])
            for r in self.rows:
                rel = r["rel"] if r["rel"] is not None else [float("nan")] * 3
                w.writerow([r["name"], r["seg"], f"{r['ref'][0]:.2f}", f"{r['ref'][1]:.2f}",
                            *(f"{v:.3f}" for v in r["raw"]), *(f"{v:.3f}" for v in rel),
                            f"{r['noise']:.3f}", r["n"], f"{r['st_mm']:.2f}", f"{r['st_deg']:.3f}",
                            int(r["warn"]), r["time"]])
        meta = dict(experiment=name, date=datetime.now().strftime("%Y-%m-%d"),
                    pitch_mm=self.f_pitch.value(), stations_base_mm=self.f_base.text(),
                    stations_height_mm=self.f_height.text(), plate_distance_mm=self.f_dist.text(),
                    notes=self.f_notes.text(), settle_s=self.f_settle.value(), record_s=self.f_rec.value(),
                    repeat_mode=self.f_repeat.isChecked(), noise_check=self.noise_check,
                    tracker=serial(self.vr, self.tr), stations=[serial(self.vr, s) for s in self.stations])
        with open(d / f"{name}_параметры.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def report(self):
        if not self.rows:
            return
        lines = [f"Отчет {self.f_name.text()} {datetime.now():%Y-%m-%d %H:%M}, шаг {self.f_pitch.value():.2f} мм",
                 f"Станции: база {self.f_base.text()}, высота {self.f_height.text()}, до плиты {self.f_dist.text()}; "
                 f"{self.f_notes.text()}"]
        if self.noise_check:
            nc = self.noise_check
            lines.append(f"Контроль шума: {nc['rms']:.2f} мм (σ {nc['sx']:.2f}/{nc['sy']:.2f}/{nc['sz']:.2f})")
        segs = sorted({r["seg"] for r in self.rows})
        self.fit_T = None
        for s in segs:
            part = [r for r in self.rows if r["seg"] == s]
            lines.append(f"\n=== Кусок {s}: записей {len(part)} ===")
            by_label: dict[str, list] = {}
            for r in part:
                by_label.setdefault(r["label"], []).append(r["raw"])
            for lab, pts in by_label.items():
                if len(pts) >= 2:
                    p = np.array(pts)
                    d = np.linalg.norm(p - p.mean(axis=0), axis=1)
                    lines.append(f"Повторяемость {lab}: записей {len(pts)}, СКО {np.sqrt((d ** 2).mean()):.2f} мм, "
                                 f"макс {d.max():.2f} мм")
            reference = {lab: next(r["ref"] for r in part if r["label"] == lab) for lab in by_label}
            measured = {lab: tuple(np.array(v[0])) for lab, v in by_label.items()}
            if len(reference) >= 4:
                try:
                    res = bind_to_axes(reference, measured)
                    e = np.array([m.residual_mm for m in res.marks])
                    lines.append(format_report(res))
                    lines.append(f"Ошибка в плане: средняя {e.mean():.2f} мм, СКО {np.sqrt((e ** 2).mean()):.2f} мм, "
                                 f"95% {np.percentile(e, 95):.2f} мм, макс {e.max():.2f} мм")
                    if s == self.seg:
                        self.fit_T = res.transform
                except ValueError as ex:
                    lines.append(f"Расчет невозможен: {ex}")
            elif len(reference) > 1:
                lines.append("Для подгонки нужно не менее 4 разных точек.")
        text = "\n".join(lines)
        with open(self.folder() / f"{self.f_name.text().strip()}_отчет.txt", "w", encoding="utf-8") as f:
            f.write(text)
        self.log("Отчет:\n" + text)
        if self.fit_T is not None:
            self.log("Красная точка на плите - живая позиция трекера по подгонке текущего куска.")

    def new_experiment(self):
        if self.phase:
            return
        if self.rows and QtWidgets.QMessageBox.question(
                self, "Новый опыт", "Начать новый опыт? Текущие записи уже сохранены.") != QtWidgets.QMessageBox.Yes:
            return
        self.rows, self.seg, self.st_ref, self.st_start = [], 1, None, None
        self.fit_T, self.noise_check, self.selected = None, None, None
        self.live_item.setData([], [])
        self.redraw_plate()
        self.log("Новый опыт. Введи имя опыта, затем «Контроль шума».")

    def closeEvent(self, ev):
        self.timer.stop()
        if self.rows:
            self.save()
        openvr.shutdown()
        super().closeEvent(ev)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    pg.setConfigOptions(antialias=True, background=PANEL, foreground=MUTED)
    f = app.font()
    f.setPointSizeF(10)
    app.setFont(f)
    try:
        w = Lab()
    except Exception as ex:  # SteamVR не запущен, нет трекера
        QtWidgets.QMessageBox.critical(None, "SteamVR", f"Не удалось подключиться: {ex}")
        return
    w.show()
    if DARK and sys.platform == "win32":   # темная рамка окна Windows 10/11
        try:
            import ctypes
            v = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(int(w.winId()), 20, ctypes.byref(v), ctypes.sizeof(v))
        except Exception:
            pass
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
