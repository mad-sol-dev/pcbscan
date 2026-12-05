"""GUI: tune parameters live, mask areas, assess the result, export."""
from __future__ import annotations

import os
import sys
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QImage, QKeySequence, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDockWidget,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsEllipseItem,
                               QGraphicsItemGroup, QGraphicsPathItem, QGraphicsPixmapItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsView, QGroupBox,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QToolButton, QVBoxLayout,
                               QWidget)

from .project import Project, Session
from .tracks import TrackParams, prim_points

DS = 4  # display resolution of the masks (1/DS)

# field, label, min, max, step, decimals   (bool and list: field, label only)
UI_DETECT = [
    ("threshold", "Threshold", -80, 200, 1, 1),
    ("green_weight", "Green subtraction", 0, 5, 0.1, 2),
    ("background_mm", "Background window [mm]", 1, 60, 0.5, 1),
    ("inverted", "Copper darker than substrate"),
    ("blue_threshold", "Blue wires (0 = off)", 0, 150, 1, 0),
    ("blue_min_mm2", "… min. area [mm²]", 0, 50, 0.1, 2),
    ("open_mm", "Remove noise [mm]", 0, 1, 0.01, 3),
    ("close_mm", "Close gaps [mm]", 0, 2, 0.01, 3),
    ("hole_fill_mm2", "Fill holes up to [mm²]", 0, 30, 0.1, 2),
    ("min_area_mm2", "Drop islands up to [mm²]", 0, 30, 0.05, 2),
    ("edge_margin_mm", "Margin to board edge [mm]", -5, 10, 0.1, 2),
]
UI_PADS = [
    ("pad_search", "Search solder pads"),
    ("pad_match", "Correlation (certain)", 0, 1, 0.01, 2),
    ("pad_match_dark", "Correlation (with hole)", 0, 1, 0.01, 2),
]
UI_TRACKS = [
    ("smooth_mm", "Smooth mask [mm]", 0, 0.5, 0.005, 3),
    ("pad_clearance_mm", "Pad zone + [mm]", 0, 1, 0.01, 3),
    ("snap_mm", "Snap radius to pad [mm]", 0, 2, 0.01, 2),
    ("spur_mm", "Drop spurs up to [mm]", 0, 5, 0.05, 2),
    ("stub_mm", "Drop stubs at pads up to [mm]", 0, 10, 0.1, 1),
    ("island_mm", "Drop pieces w/o pad up to [mm]", 0, 50, 0.5, 1),
    ("tolerance_mm", "Fitting tolerance [mm]", 0.005, 0.5, 0.005, 3),
    ("tolerance_rel", "… relative to width", 0, 1, 0.01, 2),
    ("tangential", "No kinks (corners as radii)"),
    ("line_preference", "Prefer line over arc", 0, 1, 0.05, 2),
    ("radius_min_mm", "Min. radius [mm]", 0.05, 10, 0.05, 2),
    ("radius_max_mm", "Max. radius [mm]", 1, 500, 1, 0),
    ("widths", "Widths [mm]"),
]
Q_LABELS = [
    ("copper_covered_pct", "Copper covered by tracks [%]"),
    ("copper_uncovered_mm2", "Copper without track [mm²]"),
    ("track_outside_copper_mm2", "Track outside copper [mm²]"),
    ("free_ends", "Free ends"),
    ("board_pads_connected", "Board pads/vias connected"),
    ("detected_pads_connected", "Detected pads connected"),
    ("nets", "Nets with a pad"),
    ("nets_single_pad", "… with only 1 pad"),
    ("pieces_without_pad", "Pieces without pad"),
    ("chains", "Connections"),
    ("elements", "Elements (lines + arcs)"),
    ("arcs", "… of which arcs"),
    ("time_s", "Computation time [s]"),
]

COL = {
    "copper": (40, 220, 60, 110),
    "exclude": (230, 40, 40, 110),
    "connect": (40, 120, 255, 120),
    "missing": (255, 160, 0, 200),
}


def rgba_image(mask, color):
    """uint8 mask -> RGBA QImage (copy)."""
    h, w = mask.shape
    a = np.zeros((h, w, 4), np.uint8)
    a[mask > 0] = color
    qi = QImage(a.data, w, h, a.strides[0], QImage.Format_RGBA8888)
    return qi.copy()


# ------------------------------------------------------------------ background jobs

class _Sig(QObject):
    done = Signal(object, object)
    fail = Signal(str)
    progress = Signal(str)


class Job(QRunnable):
    def __init__(self, fn, tag=None):
        super().__init__()
        self.fn = fn
        self.tag = tag
        self.sig = _Sig()
        self.setAutoDelete(False)   # the window keeps a reference until the signals are delivered

    def run(self):
        try:
            res = self.fn(self.sig.progress.emit)
        except Exception:
            res = None
            err = traceback.format_exc()
        else:
            err = None
        try:
            if err is None:
                self.sig.done.emit(self.tag, res)
            else:
                self.sig.fail.emit(err)
        except RuntimeError:
            pass  # window already closed


# ------------------------------------------------------------------ image view

class View(QGraphicsView):
    moved = Signal(float, float)

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setScene(QGraphicsScene(self))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(QColor(40, 40, 40))
        self.setMouseTracking(True)
        self._pan = None
        self._stroke = None
        self._rect = None
        self.cursor_item = QGraphicsEllipseItem()
        self.cursor_item.setPen(QPen(QColor(255, 255, 255), 0))
        self.cursor_item.setZValue(100)
        self.cursor_item.setVisible(False)
        self.scene().addItem(self.cursor_item)
        self.rect_item = QGraphicsRectItem()
        self.rect_item.setPen(QPen(QColor(255, 255, 0), 0, Qt.DashLine))
        self.rect_item.setZValue(100)
        self.rect_item.setVisible(False)
        self.scene().addItem(self.rect_item)

    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self.win.schedule_preview()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.win.schedule_preview()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.win.schedule_preview()

    def _tool(self):
        return self.win.tool

    def mousePressEvent(self, e):
        pos = self.mapToScene(e.position().toPoint())
        tool = self._tool()
        if e.button() == Qt.MiddleButton or (tool == "pan" and e.button() == Qt.LeftButton):
            self._pan = e.position()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if tool in ("ex_brush", "con_brush") and e.button() in (Qt.LeftButton, Qt.RightButton):
            val = 1 if e.button() == Qt.LeftButton else 0
            kind = "exclude" if tool == "ex_brush" else "connect"
            self._stroke = (kind, val, pos)
            self.win.stroke_begin(kind)
            self.win.stroke_seg(kind, pos, pos, val)
            return
        if tool in ("ex_rect", "con_rect") and e.button() in (Qt.LeftButton, Qt.RightButton):
            self._rect = (pos, 1 if e.button() == Qt.LeftButton else 0)
            self.rect_item.setRect(QRectF(pos, pos))
            self.rect_item.setVisible(True)
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        pos = self.mapToScene(e.position().toPoint())
        self.moved.emit(pos.x(), pos.y())
        r = self.win.brush_px()
        self.cursor_item.setRect(pos.x() - r, pos.y() - r, 2 * r, 2 * r)
        self.cursor_item.setVisible(self._tool() in ("ex_brush", "con_brush"))
        if self._pan is not None:
            d = e.position() - self._pan
            self._pan = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        if self._stroke is not None:
            kind, val, last = self._stroke
            self.win.stroke_seg(kind, last, pos, val)
            self._stroke = (kind, val, pos)
            return
        if self._rect is not None:
            self.rect_item.setRect(QRectF(self._rect[0], pos).normalized())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            self._pan = None
            self.setCursor(Qt.ArrowCursor)
            return
        if self._stroke is not None:
            self.win.stroke_end(self._stroke[0])
            self._stroke = None
            return
        if self._rect is not None:
            pos = self.mapToScene(e.position().toPoint())
            kind = "exclude" if self._tool() == "ex_rect" else "connect"
            self.win.fill_rect(kind, QRectF(self._rect[0], pos).normalized(), self._rect[1])
            self._rect = None
            self.rect_item.setVisible(False)
            return
        super().mouseReleaseEvent(e)


# ------------------------------------------------------------------ main window

class Main(QMainWindow):
    def __init__(self, project_path=None):
        super().__init__()
        self.setWindowTitle("pcbscan")
        self.resize(1500, 950)
        self.pool = QThreadPool.globalInstance()
        self.sess: Session | None = None
        self.tool = "pan"
        self.brush_mm = 1.0
        self.undo = []
        self._stroke_backup = None
        self._stroke_bbox = None
        self._preview_gen = 0
        self._busy = False
        self._loading = False
        self.items = {}
        self.track_items = []
        self.mask_disp = {}
        self._jobs = set()

        self.view = View(self)
        self.view.moved.connect(self.on_move)
        self.setCentralWidget(self.view)
        self.preview_timer = QTimer(self, singleShot=True, interval=250, timeout=self.run_preview)

        self._build_actions()
        self._build_panels()
        self.statusBar().showMessage("Open a project or create a new one")
        if project_path:
            self.open_project(project_path)

    def start_job(self, job):
        self._jobs.add(job)
        job.sig.done.connect(lambda *_: self._jobs.discard(job))
        job.sig.fail.connect(lambda *_: self._jobs.discard(job))
        self.pool.start(job)

    # -------------------------------------------------------------- layout
    def _build_actions(self):
        tb = self.addToolBar("File")
        tb.setMovable(False)

        def act(text, slot, key=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(QKeySequence(key))
            tb.addAction(a)
            return a

        act("New …", self.new_project, "Ctrl+N")
        act("Open …", self.open_dialog, "Ctrl+O")
        act("Save", self.save_project, "Ctrl+S")
        tb.addSeparator()
        self.act_run = act("Compute", self.run_full, "F5")
        act("Export …", self.export, "Ctrl+E")
        tb.addSeparator()
        act("Fit", self.fit_view, "Ctrl+0")
        a = QAction("Undo", self)
        a.setShortcut(QKeySequence.Undo)
        a.triggered.connect(self.undo_last)
        self.addAction(a)
        tb.addAction(a)

        tools = self.addToolBar("Tools")
        tools.setMovable(False)
        grp = QButtonGroup(self)
        for key, text, sc in [("pan", "Pan", "V"), ("ex_brush", "Exclude brush", "E"),
                              ("ex_rect", "Exclude rectangle", "Shift+E"),
                              ("con_brush", "Connect brush", "A"),
                              ("con_rect", "Connect rectangle", "Shift+A")]:
            b = QToolButton()
            b.setText(text)
            b.setCheckable(True)
            b.setShortcut(QKeySequence(sc))
            b.setToolTip(f"{text} ({sc}). Left button paints, right button erases, middle button pans.")
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            grp.addButton(b)
            tools.addWidget(b)
            if key == "pan":
                b.setChecked(True)
        tools.addWidget(QLabel("  Brush [mm] "))
        self.brush_spin = QDoubleSpinBox(minimum=0.1, maximum=20, singleStep=0.1, value=self.brush_mm)
        self.brush_spin.valueChanged.connect(lambda v: setattr(self, "brush_mm", v))
        tools.addWidget(self.brush_spin)
        for k, f in (("[", 1 / 1.25), ("]", 1.25)):
            a = QAction(self)
            a.setShortcut(QKeySequence(k))
            a.triggered.connect(lambda _=False, f=f: self.brush_spin.setValue(self.brush_spin.value() * f))
            self.addAction(a)

    def _param_form(self, title, obj_getter, spec, on_change):
        box = QGroupBox(title)
        form = QFormLayout(box)
        widgets = {}
        for item in spec:
            name, label = item[0], item[1]
            if name == "widths":
                w = QLineEdit()
                w.editingFinished.connect(lambda n=name: on_change(n, self._parse_list(widgets[n].text())))
            elif len(item) == 2:
                w = QCheckBox()
                w.toggled.connect(lambda v, n=name: on_change(n, bool(v)))
            else:
                _, _, lo, hi, step, dec = item
                w = QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, decimals=dec)
                w.setKeyboardTracking(False)
                w.valueChanged.connect(lambda v, n=name: on_change(n, float(v)))
            widgets[name] = w
            form.addRow(label, w)
        box._widgets = widgets
        box._getter = obj_getter
        return box

    @staticmethod
    def _parse_list(t):
        try:
            return sorted(float(x) for x in t.replace(";", ",").split(",") if x.strip())
        except ValueError:
            return TrackParams().widths

    def _build_panels(self):
        # parameters
        w = QWidget()
        lay = QVBoxLayout(w)
        self.box_det = self._param_form("Copper detection (live)", lambda: self.sess.p.detect, UI_DETECT,
                                        self.on_detect_param)
        self.box_pad = self._param_form("Solder pads", lambda: self.sess.p.detect, UI_PADS,
                                        self.on_other_param("detect"))
        self.box_trk = self._param_form("Tracks", lambda: self.sess.p.tracks, UI_TRACKS,
                                        self.on_other_param("tracks"))
        lay.addWidget(self.box_det)
        lay.addWidget(self.box_pad)
        lay.addWidget(self.box_trk)
        row = QHBoxLayout()
        self.layer_box = QComboBox()
        self.layer_box.addItems(["B.Cu", "F.Cu"])
        self.layer_box.currentTextChanged.connect(self.on_layer)
        row.addWidget(QLabel("Copper layer"))
        row.addWidget(self.layer_box)
        self.nets_chk = QCheckBox("Nets on export")
        self.nets_chk.toggled.connect(lambda v: self.sess and setattr(self.sess.p, "nets", bool(v)))
        row.addWidget(self.nets_chk)
        lay.addLayout(row)
        b = QPushButton("Compute (F5)")
        b.clicked.connect(self.run_full)
        lay.addWidget(b)
        lay.addStretch(1)
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        d = QDockWidget("Parameters", self)
        d.setWidget(sa)
        d.setFeatures(QDockWidget.DockWidgetMovable)
        self.addDockWidget(Qt.LeftDockWidgetArea, d)

        # layers + assessment
        w2 = QWidget()
        l2 = QVBoxLayout(w2)
        eb = QGroupBox("Layers")
        el = QVBoxLayout(eb)
        self.layer_chk = {}
        for key, text, on in [("photo", "Photo", True), ("copper", "Copper preview (green)", True),
                              ("exclude", "Exclude (red)", True), ("connect", "Connect (blue)", True),
                              ("tracks", "Tracks", True), ("pads", "Pads", True),
                              ("missing", "Copper without track (orange)", True),
                              ("ends", "Free ends (yellow)", True)]:
            c = QCheckBox(text)
            c.setChecked(on)
            c.toggled.connect(lambda v, k=key: self.set_layer(k, v))
            el.addWidget(c)
            self.layer_chk[key] = c
        l2.addWidget(eb)
        qb = QGroupBox("Assessment")
        ql = QVBoxLayout(qb)
        self.q_label = QLabel("Not computed yet.")
        self.q_label.setTextFormat(Qt.RichText)
        self.q_label.setWordWrap(True)
        ql.addWidget(self.q_label)
        l2.addWidget(qb)
        hb = QGroupBox("Controls")
        hl = QVBoxLayout(hb)
        hlab = QLabel("Wheel: zoom · middle button: pan<br>"
                      "Brush/rectangle: left paints, right erases<br>"
                      "[ ] brush size · Ctrl+Z undo<br>"
                      "<b>Exclude</b>: no copper here (components, logos, scanner edge)<br>"
                      "<b>Connect</b>: area belongs to a pad (edge contacts, large lands)")
        hlab.setWordWrap(True)
        hl.addWidget(hlab)
        l2.addWidget(hb)
        l2.addStretch(1)
        d2 = QDockWidget("View and assessment", self)
        d2.setWidget(w2)
        d2.setFeatures(QDockWidget.DockWidgetMovable)
        self.addDockWidget(Qt.RightDockWidgetArea, d2)

    # -------------------------------------------------------------- project
    def new_project(self):
        scan, _ = QFileDialog.getOpenFileName(self, "Choose scan", "", "Images (*.png *.tif *.tiff *.jpg)")
        if not scan:
            return
        board, _ = QFileDialog.getOpenFileName(self, "Choose KiCad board (with the scan as reference image)",
                                               os.path.dirname(scan), "KiCad PCB (*.kicad_pcb)")
        if not board:
            return
        layer, ok = QInputDialog.getItem(self, "Copper layer", "Which side does the scan show?",
                                         ["B.Cu", "F.Cu"], 0, False)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save project file",
                                              os.path.splitext(scan)[0] + ".pcbscan.json",
                                              "pcbscan (*.json)")
        if not path:
            return
        p = Project()
        p.path = path
        p.scan = p.relpath(scan)
        p.board = p.relpath(board)
        p.layer = layer
        p.save()
        self.open_project(path)

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "pcbscan (*.json)")
        if path:
            self.open_project(path)

    def open_project(self, path):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.sess = Session(Project(path), log=lambda m: self.statusBar().showMessage(str(m)))
        except Exception as ex:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Could not load project", str(ex))
            return
        QApplication.restoreOverrideCursor()
        self.undo.clear()
        self.setWindowTitle(f"pcbscan – {os.path.basename(path)}")
        self._load_params()
        self._setup_scene()
        info = self.sess.transform_info
        self.statusBar().showMessage(
            f"{self.sess.W}×{self.sess.H} px, {self.sess.s * 1000:.2f} µm/px, layer {self.sess.p.layer}, "
            f"transform: {info.get('source')} {info.get('orientation', '')}")

    def _load_params(self):
        p = self.sess.p
        self._loading = True
        for box in (self.box_det, self.box_pad, self.box_trk):
            obj = box._getter()
            for name, w in box._widgets.items():
                v = getattr(obj, name)
                w.blockSignals(True)
                if isinstance(w, QCheckBox):
                    w.setChecked(bool(v))
                elif isinstance(w, QLineEdit):
                    w.setText(", ".join(f"{x:g}" for x in v))
                else:
                    w.setValue(float(v))
                w.blockSignals(False)
        for w, setter in ((self.layer_box, lambda: self.layer_box.setCurrentText(p.layer)),
                          (self.nets_chk, lambda: self.nets_chk.setChecked(p.nets))):
            w.blockSignals(True)
            setter()
            w.blockSignals(False)
        self._loading = False

    def save_project(self):
        if not self.sess:
            return
        self.sess.save_masks()
        self.sess.p.save()
        self.statusBar().showMessage(f"Saved: {self.sess.p.path}")

    # -------------------------------------------------------------- scene
    def _setup_scene(self):
        sc = self.view.scene()
        for it in list(self.items.values()) + self.track_items:
            if it.scene():
                sc.removeItem(it)
        self.items.clear()
        self.track_items = []
        img = self.sess.img
        h, w = img.shape[:2]
        qi = QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888)
        photo = QGraphicsPixmapItem(QPixmap.fromImage(qi))
        photo.setTransformationMode(Qt.SmoothTransformation)
        photo.setZValue(0)
        sc.addItem(photo)
        self.items["photo"] = photo
        cu = QGraphicsPixmapItem()
        cu.setZValue(1)
        sc.addItem(cu)
        self.items["copper"] = cu
        for z, kind in ((2, "exclude"), (3, "connect")):
            it = QGraphicsPixmapItem()
            it.setZValue(z)
            it.setScale(DS)
            sc.addItem(it)
            self.items[kind] = it
            self.refresh_mask(kind)
        for z, key in ((4, "missing"), (6, "pads"), (7, "ends")):
            it = QGraphicsPixmapItem() if key == "missing" else QGraphicsItemGroup()
            it.setZValue(z)
            sc.addItem(it)
            self.items[key] = it
        sc.setSceneRect(QRectF(0, 0, w, h))
        for k, c in self.layer_chk.items():
            self.set_layer(k, c.isChecked())
        self.fit_view()

    def fit_view(self):
        if self.sess:
            self.view.fitInView(QRectF(0, 0, self.sess.W, self.sess.H), Qt.KeepAspectRatio)
            self.schedule_preview()

    def set_layer(self, key, on):
        if key == "tracks":
            for it in self.track_items:
                it.setVisible(on)
        elif key in self.items:
            self.items[key].setVisible(on)
        if key == "copper" and on:
            self.schedule_preview()

    def set_tool(self, k):
        self.tool = k
        self.view.cursor_item.setVisible(False)
        self.view.setCursor(Qt.ArrowCursor if k == "pan" else Qt.CrossCursor)

    def brush_px(self):
        return self.brush_mm / 2 / self.sess.s if self.sess else 10

    def on_move(self, x, y):
        if not self.sess or self._busy:
            return
        X, Y = self.sess.T.to_mm(x, y)
        self.statusBar().showMessage(f"x {x:.0f} px, y {y:.0f} px   ·   X {float(X):.2f} mm, Y {float(Y):.2f} mm")

    # -------------------------------------------------------------- painting masks
    def _mask(self, kind):
        return self.sess.exclude if kind == "exclude" else self.sess.connect

    def refresh_mask(self, kind, bbox=None):
        m = self._mask(kind)
        small = m[::DS, ::DS]
        if kind not in self.mask_disp or bbox is None:
            self.mask_disp[kind] = np.zeros(small.shape + (4,), np.uint8)
            bbox = (0, 0, self.sess.W, self.sess.H)
        arr = self.mask_disp[kind]
        x0, y0, x1, y1 = (bbox[0] // DS, bbox[1] // DS, -(-bbox[2] // DS), -(-bbox[3] // DS))
        sub = small[y0:y1, x0:x1] > 0
        a = arr[y0:y1, x0:x1]
        a[:] = 0
        a[sub] = COL[kind]
        qi = QImage(arr.data, arr.shape[1], arr.shape[0], arr.strides[0], QImage.Format_RGBA8888)
        self.items[kind].setPixmap(QPixmap.fromImage(qi))

    def stroke_begin(self, kind):
        self._stroke_backup = self._mask(kind).copy()
        self._stroke_bbox = None

    def _grow(self, bb):
        if self._stroke_bbox is None:
            self._stroke_bbox = bb
        else:
            a = self._stroke_bbox
            self._stroke_bbox = (min(a[0], bb[0]), min(a[1], bb[1]), max(a[2], bb[2]), max(a[3], bb[3]))

    def stroke_seg(self, kind, p0: QPointF, p1: QPointF, val):
        r = max(1, int(round(self.brush_px())))
        m = self._mask(kind)
        a = (int(p0.x()), int(p0.y()))
        b = (int(p1.x()), int(p1.y()))
        cv2.line(m, a, b, int(val), 2 * r + 1)
        cv2.circle(m, b, r, int(val), -1)
        bb = (max(0, min(a[0], b[0]) - r - 2), max(0, min(a[1], b[1]) - r - 2),
              min(self.sess.W, max(a[0], b[0]) + r + 2), min(self.sess.H, max(a[1], b[1]) + r + 2))
        self._grow(bb)
        self.refresh_mask(kind, bb)

    def stroke_end(self, kind):
        if self._stroke_bbox is not None:
            x0, y0, x1, y1 = self._stroke_bbox
            self.undo.append((kind, self._stroke_bbox, self._stroke_backup[y0:y1, x0:x1].copy()))
            del self.undo[:-50]
        self._stroke_backup = None
        self.schedule_preview()

    def fill_rect(self, kind, r: QRectF, val):
        x0, y0 = max(0, int(r.left())), max(0, int(r.top()))
        x1, y1 = min(self.sess.W, int(r.right()) + 1), min(self.sess.H, int(r.bottom()) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        m = self._mask(kind)
        self.undo.append((kind, (x0, y0, x1, y1), m[y0:y1, x0:x1].copy()))
        m[y0:y1, x0:x1] = val
        self.refresh_mask(kind, (x0, y0, x1, y1))
        self.schedule_preview()

    def undo_last(self):
        if not self.undo or not self.sess:
            return
        kind, (x0, y0, x1, y1), patch = self.undo.pop()
        self._mask(kind)[y0:y1, x0:x1] = patch
        self.refresh_mask(kind, (x0, y0, x1, y1))
        self.schedule_preview()

    # -------------------------------------------------------------- parameters
    def on_detect_param(self, name, value):
        if not self.sess or self._loading:
            return
        setattr(self.sess.p.detect, name, value)
        if name == "edge_margin_mm":
            self.sess.clip = self.sess._edge_clip()
        self.schedule_preview()

    def on_other_param(self, which):
        def f(name, value):
            if not self.sess or self._loading:
                return
            setattr(getattr(self.sess.p, which), name, value)
            self.statusBar().showMessage("Takes effect on the next computation (F5)")
        return f

    def on_layer(self, t):
        if self.sess:
            self.sess.p.layer = t

    # -------------------------------------------------------------- preview
    def schedule_preview(self):
        if self.sess and self.layer_chk["copper"].isChecked():
            self.preview_timer.start()

    def run_preview(self):
        if not self.sess:
            return
        vr = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        x0, y0 = max(0, int(vr.left())), max(0, int(vr.top()))
        x1, y1 = min(self.sess.W, int(vr.right()) + 1), min(self.sess.H, int(vr.bottom()) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        self._preview_gen += 1
        gen = self._preview_gen
        sess = self.sess
        region = (x0, y0, x1, y1)

        def work(_progress):
            m = sess.preview(region)
            area = m.shape[0] * m.shape[1]
            k = 1
            while area / (k * k) > 4e6:
                k += 1
            if k > 1:
                m = cv2.resize(m, (m.shape[1] // k, m.shape[0] // k), interpolation=cv2.INTER_NEAREST)
            return (region, k, m)

        job = Job(work, gen)
        job.sig.done.connect(self._preview_done)
        job.sig.fail.connect(lambda t: self.statusBar().showMessage("Preview error: " + t.splitlines()[-1]))
        self.statusBar().showMessage("Preview …")
        self.start_job(job)

    def _preview_done(self, gen, res):
        if gen != self._preview_gen:
            return
        (x0, y0, x1, y1), k, m = res
        it = self.items["copper"]
        it.setPixmap(QPixmap.fromImage(rgba_image(m, COL["copper"])))
        it.setPos(x0, y0)
        it.setScale(k)
        cu_mm2 = m.sum() * (k * self.sess.s) ** 2
        self.statusBar().showMessage(f"Preview: {cu_mm2:.0f} mm² of copper in the visible area")

    # -------------------------------------------------------------- compute
    def run_full(self):
        if not self.sess or self._busy:
            return
        self._busy = True
        self.act_run.setEnabled(False)
        sess = self.sess
        job = Job(lambda progress: sess.run(progress=progress))
        job.sig.progress.connect(lambda m: self.statusBar().showMessage(f"Computing: {m}"))
        job.sig.done.connect(lambda _t, _r: self._full_done())
        job.sig.fail.connect(self._full_fail)
        self.start_job(job)

    def _full_fail(self, tb):
        self._busy = False
        self.act_run.setEnabled(True)
        QMessageBox.critical(self, "Computation failed", tb[-2000:])

    def _full_done(self):
        self._busy = False
        self.act_run.setEnabled(True)
        s = self.sess
        sc = self.view.scene()
        for it in self.track_items:
            sc.removeItem(it)
        self.track_items = []
        by_w = {}
        for pr in s.result.prims:
            path = by_w.setdefault(pr[-1], QPainterPath())
            for pts in prim_points(pr):
                path.moveTo(*pts[0])
                for x, y in pts[1:]:
                    path.lineTo(x, y)
        on = self.layer_chk["tracks"].isChecked()
        for w, path in by_w.items():
            it = QGraphicsPathItem(path)
            pen = QPen(QColor(220, 30, 30, 170), w / s.s)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            it.setPen(pen)
            it.setZValue(5)
            it.setVisible(on)
            sc.addItem(it)
            self.track_items.append(it)
        # copper without track
        it = self.items["missing"]
        it.setPixmap(QPixmap.fromImage(rgba_image(s.missing[::2, ::2], COL["missing"])))
        it.setScale(2)
        # pads and free ends
        for key in ("pads", "ends"):
            g = self.items[key]
            for c in g.childItems():
                g.removeFromGroup(c)
                sc.removeItem(c)
        nb = s.n_board_pads
        for i, (x, y, r) in enumerate(s.pads):
            used = s.result.pad_used[i]
            e = QGraphicsEllipseItem(x - r, y - r, 2 * r, 2 * r)
            col = QColor(60, 140, 255) if i < nb else QColor(0, 230, 230)
            e.setPen(QPen(col, 0, Qt.SolidLine if used else Qt.DotLine))
            if used:
                e.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 90)))
            self.items["pads"].addToGroup(e)
        rr = 0.6 / s.s
        for x, y in s.result.free_ends:
            e = QGraphicsEllipseItem(x - rr, y - rr, 2 * rr, 2 * rr)
            pen = QPen(QColor(255, 230, 0), 3)
            pen.setCosmetic(True)
            e.setPen(pen)
            self.items["ends"].addToGroup(e)
        for k in ("pads", "ends", "missing"):
            self.items[k].setVisible(self.layer_chk[k].isChecked())
        rows = "".join(f"<tr><td>{lab}</td><td align='right'><b>{s.quality.get(k, '')}</b></td></tr>"
                       for k, lab in Q_LABELS)
        self.q_label.setText(f"<table width='100%'>{rows}</table>")
        self.statusBar().showMessage(f"Computed in {s.quality.get('time_s')} s")

    # -------------------------------------------------------------- export
    def export(self):
        if not self.sess:
            return
        if self.sess.result is None:
            QMessageBox.information(self, "Export", "Compute first (F5).")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save board with tracks as",
                                              self.sess.p.default_output(), "KiCad PCB (*.kicad_pcb)")
        if not path:
            return
        if os.path.abspath(path) == os.path.abspath(self.sess.p.abspath(self.sess.p.board)):
            if QMessageBox.question(self, "Export", "Overwrite the input board? "
                                    "It must be closed in KiCad.") != QMessageBox.Yes:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            info = self.sess.export(path)
            self.sess.p.output = self.sess.p.relpath(path)
        except Exception as ex:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export failed", str(ex))
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, "Export", "\n".join(f"{k}: {v}" for k, v in info.items()))

    def closeEvent(self, e):
        if self.sess and (self.undo or self.sess.result is not None):
            r = QMessageBox.question(self, "Quit", "Save project and masks?",
                                     QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                e.ignore()
                return
            if r == QMessageBox.Yes:
                self.save_project()
        e.accept()


def run_gui(project=None):
    app = QApplication.instance() or QApplication(sys.argv)
    w = Main(project)
    w.show()
    return app.exec()
