import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from numba import njit
from PIL import Image, ImageDraw
from matplotlib import colormaps
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg
from src.particle_simulator import ParticleSimulator
from src.field_probe import calculate_probe_values

pg.setConfigOptions(
    antialias=False,
    background="#0d1117",
    foreground="#dce3eb",
    imageAxisOrder="row-major"
)


@njit(cache=True, nogil=True)
def field_at(x, y, charges, positions):
    ex = 0.0
    ey = 0.0
    for i in range(len(charges)):
        dx = x - positions[i, 0]
        dy = y - positions[i, 1]
        r2 = dx*dx + dy*dy
        if charges[i] != 0 and r2 < 1e-12:
            return 0.0, 0.0
        if charges[i] != 0:
            f = 8.9875517923e9 * charges[i] / (r2 * np.sqrt(r2))
            ex += f*dx
            ey += f*dy
    return ex, ey


@njit(cache=True, nogil=True)
def trace_streamlines(charges, positions, bounds, nx, ny):
    xmin, xmax, ymin, ymax = bounds
    w, h = xmax-xmin, ymax-ymin
    step = min(w/nx, h/ny)*0.28
    occupied = np.zeros((ny, nx), np.uint8)
    paths = np.zeros((nx*ny, 801, 3))
    lengths = np.zeros(nx*ny, np.int32)
    count = 0
    for ring in range((max(nx, ny)+1)//2):
        for iy in range(ny):
            for ix in range(nx):
                if min(ix, iy, nx-1-ix, ny-1-iy) != ring or occupied[iy, ix]:
                    continue
                sx = xmin+(ix+0.5)*w/nx
                sy = ymin+(iy+0.5)*h/ny
                path = np.zeros((801, 3))
                ex, ey = field_at(sx, sy, charges, positions)
                path[400] = sx, sy, np.hypot(ex, ey)
                lo, hi = 400, 400
                for sign in (-1, 1):
                    x, y = sx, sy
                    for j in range(1, 401):
                        ex, ey = field_at(x, y, charges, positions)
                        m = np.hypot(ex, ey)
                        if m < 1e-15:
                            break
                        mx, my = x+sign*step*ex/(2*m), y+sign*step*ey/(2*m)
                        ex, ey = field_at(mx, my, charges, positions)
                        m = np.hypot(ex, ey)
                        if m < 1e-15:
                            break
                        x += sign*step*ex/m
                        y += sign*step*ey/m
                        if not (xmin <= x < xmax and ymin <= y < ymax):
                            break
                        cx, cy = int((x-xmin)/w*nx), int((y-ymin)/h*ny)
                        if occupied[cy, cx]:
                            break
                        near = False
                        for k in range(len(charges)):
                            if charges[k] != 0 and np.hypot(x-positions[k,0], y-positions[k,1]) < step:
                                near = True
                                break
                        if near:
                            break
                        idx = 400+sign*j
                        ex, ey = field_at(x, y, charges, positions)
                        path[idx] = x, y, np.hypot(ex, ey)
                        lo, hi = min(lo, idx), max(hi, idx)
                if hi-lo < 5:
                    continue
                n = hi-lo+1
                paths[count, :n] = path[lo:hi+1]
                lengths[count] = n
                count += 1
                for j in range(lo, hi+1):
                    cx = int((path[j,0]-xmin)/w*nx)
                    cy = int((path[j,1]-ymin)/h*ny)
                    if 0 <= cx < nx and 0 <= cy < ny:
                        occupied[cy,cx] = 1
    return paths[:count], lengths[:count]


def render_streamlines(charges, positions, bounds):
    start = time.perf_counter()
    xmin, xmax, ymin, ymax = bounds
    ratio = (xmax-xmin)/(ymax-ymin)
    width = int(np.clip(850*ratio, 400, 1400))
    height = int(np.clip(width/ratio, 300, 1200))
    nx = int(np.clip(40*np.sqrt(ratio), 20, 70))
    ny = int(np.clip(40/np.sqrt(ratio), 20, 70))
    paths, lengths = trace_streamlines(charges, positions, bounds, nx, ny)
    image = Image.new('RGBA', (width*2, height*2))
    draw = ImageDraw.Draw(image)
    palette = (colormaps['turbo'](np.linspace(0.10, 0.90, 256))*255).astype(np.uint8)
    for path, n in zip(paths, lengths):
        p = path[:n]
        xy = np.column_stack(((p[:,0]-xmin)/(xmax-xmin)*(width*2-1), (ymax-p[:,1])/(ymax-ymin)*(height*2-1)))
        values = np.clip((np.log10(np.maximum(p[:,2], 0.001))+3)/6, 0, 1)
        colors = palette[(values*255).astype(int)]
        for j in range(n-1):
            draw.line([tuple(xy[j]), tuple(xy[j+1])], fill=tuple(colors[j]), width=int(3+3*values[j]))
        j = n//2
        direction = xy[j+1]-xy[j-1]
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction /= norm
            tip = xy[j]+direction*11
            base = xy[j]-direction*15
            side = np.array([-direction[1], direction[0]])*8
            draw.polygon([tuple(tip), tuple(base+side), tuple(base-side)], fill=tuple(colors[j]))
    rgba = np.asarray(image.resize((width,height), Image.Resampling.LANCZOS))[::-1].copy()
    return rgba, (time.perf_counter()-start)*1000


class ScrollSafeSpinBox(QtWidgets.QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class ScrollSafeComboBox(QtWidgets.QComboBox):
    def wheelEvent(self, event):
        event.ignore()


class SimulationView(pg.ViewBox):

    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.dragged_charge = None
        self.dragged_particle = False

    def mouseDragEvent(self, event, axis=None):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mouseDragEvent(event, axis)
            return

        if event.isStart():
            point = self.mapSceneToView(event.buttonDownScenePos())

            particle = self.simulator.particle

            if particle is not None and not particle.running:
                position = particle.get_position()
                distance = np.linalg.norm(
                    position - np.array([point.x(), point.y()])
                )

                if distance <= max(self.viewPixelSize()) * 15:
                    self.dragged_particle = True
                    self.dragged_charge = None
                    event.accept()
                    return

            self.dragged_charge = self.simulator.find_charge(
                point.x(), point.y()
            )

            if self.dragged_charge is not None:
                self.simulator.begin_drag(self.dragged_charge)

        if self.dragged_particle:
            event.accept()
            point = self.mapSceneToView(event.scenePos())

            self.simulator.particle_x.setValue(point.x())
            self.simulator.particle_y.setValue(point.y())
            self.simulator.create_particle()

            if event.isFinish():
                self.dragged_particle = False

            return

        if self.dragged_charge is None:
            super().mouseDragEvent(event, axis)
            return

        event.accept()
        point = self.mapSceneToView(event.scenePos())

        self.simulator.move_charge(
            self.dragged_charge, point.x(), point.y()
        )

        if event.isFinish():
            self.simulator.end_drag()
            self.dragged_charge = None


class ElectricFieldSimulator(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Electric Field Simulator")
        self.resize(1500, 900)

        self.charges = np.array([5e-9, -5e-9])
        self.positions = np.array([[-2.0, 0.0], [2.0, 0.0]])

        self.selected_charge = 0
        self.domain = 5.0
        self.particle = None
        self.probe_point = None

        self.dragging = False
        self.placing_particle = False
        self.field_dirty = False

        self.last_field_update = 0.0
        self.last_text_update = 0.0
        self.last_fps_update = time.perf_counter()

        self.frame_count = 0
        self.fps = 0.0
        self.physics_time = 0.0
        self.render_time = 0.0

        self.field_cache_key = None
        self.potential_cache_key = None

        self.executor = ThreadPoolExecutor(max_workers=1)
        self.render_future = None
        self.render_key = None
        self.render_bounds = None
        self.failed_key = None
        self.status = "Ready"

        self.build_interface()

        self.range_timer = QtCore.QTimer(self)
        self.range_timer.setSingleShot(True)
        self.range_timer.timeout.connect(self.refresh_visible_field)

        self.view.sigRangeChanged.connect(self.schedule_range_update)

        self.update_sources()
        self.sync_source_inputs()

        bounds = self.visible_bounds()

        rgba, elapsed = render_streamlines(
            self.charges.copy(),
            self.positions.copy(),
            bounds
        )

        xmin, xmax, ymin, ymax = bounds

        self.field_image.setImage(
            rgba, autoLevels=False
        )

        self.field_image.setRect(
            QtCore.QRectF(
                xmin, ymin,
                xmax - xmin,
                ymax - ymin
            )
        )

        self.field_cache_key = self.cache_key()
        self.render_time = elapsed
        self.field_image.show()
        self.vector_preview.hide()

        self.update_field()

        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(16)

    def build_interface(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        layout = QtWidgets.QHBoxLayout(central)

        self.setStyleSheet("""
            QWidget {
                background-color: #0d1117;
                color: #e6edf3;
                font-size: 13px;
            }

            QGroupBox {
                border: 1px solid #30363d;
                border-radius: 6px;
                margin-top: 12px;
                padding: 10px;
                font-weight: bold;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }

            QPushButton {
                background-color: #21262d;
                border: 1px solid #484f58;
                border-radius: 5px;
                padding: 8px;
            }

            QPushButton:hover {
                background-color: #30363d;
            }

            QPushButton:pressed {
                background-color: #484f58;
            }

            QDoubleSpinBox, QComboBox {
                background-color: #161b22;
                border: 1px solid #484f58;
                border-radius: 4px;
                padding: 4px;
                min-height: 20px;
            }

            QLabel {
                color: #e6edf3;
            }
        """)

        left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        layout.addWidget(left_panel, 4)

        self.view = SimulationView(self)
        self.plot = pg.PlotWidget(viewBox=self.view)

        self.plot.setTitle(
            "Electric Field Simulator",
            color="#ffffff",
            size="16pt"
        )

        self.plot.setLabel("bottom", "x", units="m")
        self.plot.setLabel("left", "y", units="m")

        self.plot.showGrid(x=True, y=True, alpha=0.045)
        self.plot.setAspectLocked(True)
        self.plot.disableAutoRange()

        self.plot.setRange(
            xRange=(-5, 5),
            yRange=(-5, 5),
            padding=0
        )

        self.dashboard = QtWidgets.QLabel(
            "NO PARTICLE | t = 0.000 s"
        )
        self.dashboard.setWordWrap(True)
        self.dashboard.setStyleSheet(
            "background: #161b22;"
            "border: 1px solid #30363d;"
            "border-radius: 6px;"
            "padding: 10px;"
            "font-family: Consolas;"
            "font-size: 13px;"
            "color: #e6edf3;"
        )
        left_layout.addWidget(self.dashboard)
        left_layout.addWidget(self.plot, 1)

        self.potential_image = pg.ImageItem()
        self.potential_image.setZValue(-10)
        self.plot.addItem(self.potential_image)

        self.potential_colormap = pg.ColorMap(
            np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
            np.array([
                [30, 95, 220],
                [20, 45, 100],
                [13, 17, 23],
                [110, 30, 30],
                [245, 75, 65]
            ], dtype=np.ubyte)
        )

        self.potential_image.setLookupTable(
            self.potential_colormap.getLookupTable(nPts=256)
        )

        self.potential_image.hide()

        self.contours = []
        self.potential_labels = []

        for _ in range(13):
            contour = pg.IsocurveItem(
                level=0,
                pen=pg.mkPen("#94a3b8", width=1),
                axisOrder="row-major"
            )

            contour.setParentItem(self.potential_image)
            contour.hide()
            self.contours.append(contour)

            label = pg.TextItem(
                anchor=(0.5, 0.5),
                color="#e6edf3",
                fill=pg.mkBrush(13, 17, 23, 235)
            )
            label.setZValue(4)
            self.plot.addItem(label, ignoreBounds=True)
            label.hide()
            self.potential_labels.append(label)

        self.field_image = pg.ImageItem()
        self.field_image.setZValue(1)
        self.plot.addItem(self.field_image, ignoreBounds=True)
        self.field_image.hide()

        self.vector_preview = pg.PlotDataItem(
            pen=pg.mkPen("#38bdf8", width=1),
            connect="finite"
        )

        self.vector_preview.setZValue(2)
        self.plot.addItem(self.vector_preview)
        self.vector_preview.hide()

        self.source_markers = pg.ScatterPlotItem(
            size=16,
            pen=pg.mkPen("white", width=1.5)
        )

        self.source_markers.setZValue(10)
        self.plot.addItem(self.source_markers)

        self.selection_marker = pg.ScatterPlotItem(
            size=23,
            brush=pg.mkBrush(0, 0, 0, 0),
            pen=pg.mkPen("#ffffff", width=1.5)
        )

        self.selection_marker.setZValue(11)
        self.plot.addItem(self.selection_marker)

        self.source_labels = []

        self.trajectory_item = pg.PlotDataItem(
            pen=pg.mkPen("#a3e635", width=1.8),
            antialias=True
        )

        self.trajectory_item.setZValue(5)
        self.plot.addItem(self.trajectory_item)

        self.particle_item = pg.ScatterPlotItem(
            size=15,
            brush=pg.mkBrush("#a3e635"),
            pen=pg.mkPen("white", width=1)
        )

        self.particle_item.setZValue(12)
        self.plot.addItem(self.particle_item)

        self.probe_item = pg.ScatterPlotItem(
            size=13,
            symbol="x",
            brush=pg.mkBrush("#facc15"),
            pen=pg.mkPen("#facc15")
        )

        self.probe_item.setZValue(13)
        self.plot.addItem(self.probe_item)

        self.probe_vector = pg.PlotDataItem(
            pen=pg.mkPen("#facc15", width=2),
            connect="finite",
            antialias=True
        )

        self.probe_vector.setZValue(13)
        self.plot.addItem(self.probe_vector)

        self.plot.scene().sigMouseClicked.connect(self.on_plot_click)

        controls = QtWidgets.QHBoxLayout()

        self.add_button(
            controls, "+ Positive",
            lambda: self.add_charge(5e-9), "#54252b"
        )

        self.add_button(
            controls, "+ Negative",
            lambda: self.add_charge(-5e-9), "#163d52"
        )

        self.add_button(controls, "Remove Charge", self.remove_charge)
        self.add_button(controls, "Reset All", self.reset_all)

        left_layout.addLayout(controls)

        view_controls = QtWidgets.QHBoxLayout()

        self.view_mode = QtWidgets.QComboBox()

        self.view_mode.addItems([
            "Electric Field",
            "Equipotential",
            "Combined"
        ])

        self.view_mode.currentTextChanged.connect(self.change_view)

        view_controls.addWidget(self.view_mode)

        self.add_button(view_controls, "Fit Domain", self.fit_domain)
        self.add_button(view_controls, "Clear Probe", self.clear_probe)

        left_layout.addLayout(view_controls)

        self.color_label = QtWidgets.QLabel(
            "|E|: 0.001 (blue) → 1000 (red) N/C · fixed log scale"
        )

        self.color_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignCenter
        )

        self.color_label.hide()

        self.field_scale = pg.PlotWidget()
        self.field_scale.setFixedHeight(65)
        self.field_scale.setMouseEnabled(x=False, y=False)
        self.field_scale.hideButtons()
        self.field_scale.hideAxis("left")
        self.field_scale.setMenuEnabled(False)

        self.field_scale.setRange(
            xRange=(-3, 3),
            yRange=(0, 1),
            padding=0
        )

        self.field_scale.getAxis("bottom").setTicks([
            [
                (-3, "0.001"),
                (-2, "0.01"),
                (-1, "0.1"),
                (0, "1"),
                (1, "10"),
                (2, "100"),
                (3, "1000")
            ]
        ])

        self.field_scale.setLabel(
            "bottom", "Electric field magnitude (N/C)"
        )

        field_colors = (
            colormaps["turbo"](
                np.linspace(0.10, 0.90, 256)
            ) * 255
        ).astype(np.uint8)

        field_strip = np.tile(
            field_colors[None, :, :], (8, 1, 1)
        )

        field_bar = pg.ImageItem()
        field_bar.setImage(field_strip, autoLevels=False)
        field_bar.setRect(QtCore.QRectF(-3, 0, 6, 1))

        self.field_scale.addItem(field_bar)
        self.field_scale.disableAutoRange()
        left_layout.addWidget(self.field_scale)

        self.voltage_scale = pg.PlotWidget()
        self.voltage_scale.setFixedHeight(65)
        self.voltage_scale.setMouseEnabled(x=False, y=False)
        self.voltage_scale.hideButtons()
        self.voltage_scale.hideAxis("left")
        self.voltage_scale.setMenuEnabled(False)
        self.voltage_scale.setLabel(
            "bottom", "Electric potential (V)"
        )

        voltage_colors = (
            self.potential_colormap.getLookupTable(nPts=256)
        )

        voltage_strip = np.tile(
            voltage_colors[None, :, :], (8, 1, 1)
        )

        self.voltage_bar = pg.ImageItem()
        self.voltage_bar.setImage(
            voltage_strip, autoLevels=False
        )
        self.voltage_scale.addItem(self.voltage_bar)
        self.voltage_scale.disableAutoRange()

        left_layout.addWidget(self.voltage_scale)
        self.voltage_scale.hide()

        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn
        )
        scroll.verticalScrollBar().setSingleStep(30)
        scroll.setMinimumWidth(340)
        scroll.setMaximumWidth(400)
        scroll.setWidget(right_panel)

        layout.addWidget(scroll, 1)

        source_group = QtWidgets.QGroupBox("01 - SOURCE CHARGES")
        source_form = QtWidgets.QFormLayout(source_group)

        self.source_x = self.create_spinbox(-2, -10000, 10000)
        self.source_y = self.create_spinbox(0, -10000, 10000)
        self.source_q = self.create_spinbox(5, -1000, 1000)

        source_form.addRow("x (m)", self.source_x)
        source_form.addRow("y (m)", self.source_y)
        source_form.addRow("Charge (nC)", self.source_q)

        self.add_button(
            source_form,
            "Apply Source Values",
            self.apply_source
        )

        right_layout.addWidget(source_group)

        particle_group = QtWidgets.QGroupBox("02 - TEST PARTICLE")
        particle_form = QtWidgets.QFormLayout(particle_group)

        instructions = QtWidgets.QLabel(
            "1. Place the particle on the graph.\n"
            "2. Set its physical parameters.\n"
            "3. Apply parameters and start."
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("color: #94a3b8;")
        particle_form.addRow(instructions)

        self.particle_x = self.create_spinbox(0, -10000, 10000)
        self.particle_y = self.create_spinbox(2, -10000, 10000)

        self.particle_vx = self.create_spinbox(
            0, -100000, 100000
        )

        self.particle_vy = self.create_spinbox(
            1, -100000, 100000
        )

        self.particle_q = self.create_spinbox(1, -1000, 1000)

        self.particle_mass = self.create_spinbox(
            1, 0.000001, 1000000, decimals=6
        )

        particle_form.addRow("Initial x (m)", self.particle_x)
        particle_form.addRow("Initial y (m)", self.particle_y)
        particle_form.addRow("Velocity x (m/s)", self.particle_vx)
        particle_form.addRow("Velocity y (m/s)", self.particle_vy)
        particle_form.addRow("Charge (nC)", self.particle_q)
        particle_form.addRow("Mass (µg)", self.particle_mass)

        self.integrator = ScrollSafeComboBox()

        self.integrator.addItems(["Euler", "RK4", "Verlet"])
        self.integrator.setCurrentText("RK4")

        self.integrator.currentTextChanged.connect(
            self.change_integrator
        )

        particle_form.addRow("Integrator", self.integrator)

        self.add_button(
            particle_form,
            "Apply Particle Parameters",
            self.apply_particle_parameters
        )

        self.add_button(
            particle_form,
            "Place Particle on Graph",
            self.place_particle
        )

        self.start_button = self.add_button(
            particle_form,
            "Start Simulation",
            self.toggle_particle,
            "#24543b"
        )

        self.add_button(
            particle_form,
            "Reset Particle",
            self.reset_particle
        )

        self.add_button(
            particle_form,
            "Remove Particle",
            self.remove_particle,
            "#54252b"
        )

        self.start_button.setEnabled(False)

        right_layout.addWidget(particle_group)

        probe_group = QtWidgets.QGroupBox("03 - FIELD PROBE")
        probe_layout = QtWidgets.QVBoxLayout(probe_group)

        self.probe_label = QtWidgets.QLabel(
            "Right-click the graph to measure E and V.\n"
            "The yellow cross is a measurement probe."
        )
        self.probe_label.setWordWrap(True)

        probe_layout.addWidget(self.probe_label)
        right_layout.addWidget(probe_group)

        data_group = QtWidgets.QGroupBox("04 - SIMULATION DATA")
        data_layout = QtWidgets.QVBoxLayout(data_group)

        self.data_label = QtWidgets.QLabel("No test particle placed.")
        self.data_label.setStyleSheet("font-family: Consolas;")
        self.data_label.setWordWrap(True)

        data_layout.addWidget(self.data_label)
        right_layout.addWidget(data_group)

        self.performance_label = QtWidgets.QLabel("Update FPS: 0")
        right_layout.addWidget(self.performance_label)

        self.status_label = QtWidgets.QLabel("Ready")
        self.status_label.setWordWrap(True)

        right_layout.addWidget(self.status_label)
        right_layout.addStretch()

    def create_spinbox(
        self, value, minimum, maximum, decimals=4
    ):
        spinbox = ScrollSafeSpinBox()
        spinbox.setDecimals(decimals)
        spinbox.setRange(minimum, maximum)
        spinbox.setValue(value)
        spinbox.setSingleStep(0.1)
        spinbox.setKeyboardTracking(False)
        return spinbox

    def add_button(self, layout, text, callback, color=None):
        button = QtWidgets.QPushButton(text)

        button.clicked.connect(
            lambda checked=False: callback()
        )

        if color is not None:
            button.setStyleSheet(
                f"background-color: {color};"
            )

        if isinstance(layout, QtWidgets.QFormLayout):
            layout.addRow(button)
        else:
            layout.addWidget(button)

        return button

    def set_status(self, status):
        self.status = status
        self.status_label.setText(status)

    def visible_bounds(self):
        ranges = self.view.viewRange()

        return (
            ranges[0][0],
            ranges[0][1],
            ranges[1][0],
            ranges[1][1]
        )

    def cache_key(self):
        bounds = self.visible_bounds()

        return (
            self.charges.tobytes(),
            self.positions.tobytes(),
            tuple(round(value, 7) for value in bounds)
        )

    def invalidate_cache(self):
        self.field_cache_key = None
        self.potential_cache_key = None
        self.failed_key = None

    def schedule_range_update(self, *args):
        self.range_timer.start(60)

    def refresh_visible_field(self):
        self.update_field(fast=self.dragging)

    def calculate_field(self, points):
        points = np.asarray(points, dtype=float)
        field = np.zeros_like(points)

        for charge, position in zip(
            self.charges, self.positions
        ):
            if charge == 0:
                continue

            displacement = points - position

            distance_squared = np.sum(
                displacement ** 2, axis=-1
            )

            safe_distance = np.maximum(
                distance_squared, 1e-12
            )

            field += (
                8.9875517923e9
                * charge
                * displacement
                / safe_distance[..., None] ** 1.5
            )

        return field

    def calculate_potential(self, points):
        points = np.asarray(points, dtype=float)

        potential = np.zeros(points.shape[:-1])

        for charge, position in zip(
            self.charges, self.positions
        ):
            if charge == 0:
                continue

            displacement = points - position

            distance = np.linalg.norm(
                displacement, axis=-1
            )

            potential += (
                8.9875517923e9
                * charge
                / np.maximum(distance, 1e-6)
            )

        return potential

    def create_arrow_segments(self, points, directions, length):
        points = np.asarray(points)
        directions = np.asarray(directions)

        perpendicular = np.column_stack([
            -directions[:, 1],
            directions[:, 0]
        ])

        left = (
            points
            - directions * length
            + perpendicular * length * 0.45
        )

        right = (
            points
            - directions * length
            - perpendicular * length * 0.45
        )

        segments = np.full(
            (len(points), 4, 2), np.nan
        )

        segments[:, 0] = left
        segments[:, 1] = points
        segments[:, 2] = right

        return segments.reshape(-1, 2)

    def update_streamlines(self):
        key = self.cache_key()
        if key == self.field_cache_key or key == self.failed_key:
            return
        if self.render_future is not None:
            return
        self.render_key = key
        self.render_bounds = self.visible_bounds()
        self.render_future = self.executor.submit(
            render_streamlines, self.charges.copy(), self.positions.copy(), self.render_bounds
        )

    def poll_render(self):
        if self.render_future is None or not self.render_future.done():
            return
        future = self.render_future
        self.render_future = None
        try:
            rgba, elapsed = future.result()
        except Exception as error:
            self.failed_key = self.render_key
            self.set_status(f"Rendering error: {error}")
        else:
            if self.render_key == self.cache_key() and not self.dragging:
                xmin, xmax, ymin, ymax = self.render_bounds
                self.field_image.setImage(rgba, autoLevels=False)
                self.field_image.setRect(QtCore.QRectF(xmin, ymin, xmax-xmin, ymax-ymin))
                self.field_cache_key = self.render_key
                self.render_time = elapsed
                self.update_performance_label()
        if not self.dragging and self.view_mode.currentText() != "Equipotential":
            ready = self.field_cache_key == self.cache_key()
            self.field_image.show()
            self.vector_preview.hide()
            if not ready:
                self.update_vector_preview()
                self.update_streamlines()

    def closeEvent(self, event):
        self.timer.stop()
        self.range_timer.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)

    def update_vector_preview(self):
        xmin, xmax, ymin, ymax = self.visible_bounds()

        span = min(xmax - xmin, ymax - ymin)

        spacing = span / 20

        nx = int(
            np.clip((xmax - xmin) / spacing, 10, 40)
        )

        ny = int(
            np.clip((ymax - ymin) / spacing, 10, 40)
        )

        x = np.linspace(xmin, xmax, nx)
        y = np.linspace(ymin, ymax, ny)

        X, Y = np.meshgrid(x, y)

        points = np.column_stack([
            X.ravel(),
            Y.ravel()
        ])

        field = self.calculate_field(points)

        magnitude = np.linalg.norm(
            field, axis=1, keepdims=True
        )

        directions = np.divide(
            field,
            magnitude,
            out=np.zeros_like(field),
            where=magnitude > 1e-12
        )

        length = spacing * 0.65 * np.clip((np.log10(np.maximum(magnitude, 0.001)) + 3) / 6, 0, 1)

        tips = points + directions * length

        perpendicular = np.column_stack([
            -directions[:, 1],
            directions[:, 0]
        ])

        left = (
            tips
            - directions * length * 0.35
            + perpendicular * length * 0.22
        )

        right = (
            tips
            - directions * length * 0.35
            - perpendicular * length * 0.22
        )

        segments = np.full(
            (len(points), 7, 2), np.nan
        )

        segments[:, 0] = points
        segments[:, 1] = tips
        segments[:, 3] = left
        segments[:, 4] = tips
        segments[:, 5] = right

        segments = segments.reshape(-1, 2)

        self.vector_preview.setData(
            segments[:, 0],
            segments[:, 1],
            connect="finite"
        )

    def update_potential(self, fast=False):
        key = self.cache_key()

        if not fast and key == self.potential_cache_key:
            self.potential_image.setOpacity(
                0.45 if self.view_mode.currentText() == "Combined"
                else 0.85
            )
            for label in self.potential_labels:
                label.setVisible(bool(label.toPlainText()))
            return

        xmin, xmax, ymin, ymax = self.visible_bounds()

        resolution = 55 if fast else 180

        dx = (xmax - xmin) / resolution
        dy = (ymax - ymin) / resolution

        x = np.linspace(
            xmin + dx / 2,
            xmax - dx / 2,
            resolution
        )

        y = np.linspace(
            ymin + dy / 2,
            ymax - dy / 2,
            resolution
        )

        X, Y = np.meshgrid(x, y)

        points = np.stack([X, Y], axis=-1)

        potential = self.calculate_potential(points)

        limit = max(
            np.percentile(np.abs(potential), 98),
            1e-9
        )

        self.potential_image.setImage(
            potential,
            autoLevels=False,
            levels=(-limit, limit)
        )

        self.potential_image.setRect(
            QtCore.QRectF(
                xmin,
                ymin,
                xmax - xmin,
                ymax - ymin
            )
        )

        self.potential_image.setOpacity(
            0.45 if self.view_mode.currentText() == "Combined"
            else 0.85
        )

        self.voltage_bar.setRect(
            QtCore.QRectF(-limit, 0, 2 * limit, 1)
        )

        self.voltage_scale.setRange(
            xRange=(-limit, limit),
            yRange=(0, 1),
            padding=0
        )

        self.voltage_scale.getAxis("bottom").setTicks([
            [
                (float(v), f"{v:.3g}")
                for v in np.linspace(-limit, limit, 5)
            ]
        ])

        for label in self.potential_labels:
            label.hide()
            label.setText("")

        if fast:
            for contour in self.contours:
                contour.hide()

            self.potential_cache_key = None
            return

        levels = limit * np.array([
            -0.95,
            -0.70,
            -0.50,
            -0.32,
            -0.18,
            -0.08,
            0.0,
            0.08,
            0.18,
            0.32,
            0.50,
            0.70,
            0.95
        ])

        for contour, level in zip(
            self.contours, levels
        ):
            if level < 0:
                color = "#82aaff"
            elif level > 0:
                color = "#ff9990"
            else:
                color = "#dce3eb"

            contour.setPen(
                pg.mkPen(
                    color,
                    width=1,
                    style=QtCore.Qt.PenStyle.DashLine
                )
            )

            contour.setData(potential)
            contour.setLevel(float(level))

            contour.setVisible(
                bool(np.min(potential) < level < np.max(potential))
            )

        used_positions = []
        pixel_x, pixel_y = self.view.viewPixelSize()

        for label, level in zip(self.potential_labels, levels):
            if not np.min(potential) < level < np.max(potential):
                continue

            paths = pg.isocurve(
                potential.T,
                float(level),
                connected=True,
                extendToEdge=True
            )

            if not paths:
                continue

            path = max(paths, key=len)

            if len(path) < 8:
                continue

            for fraction in (0.5, 0.25, 0.75, 0.15, 0.85):
                point = path[int(fraction * (len(path) - 1))]

                px = xmin + point[0] * dx
                py = ymin + point[1] * dy

                if any(
                    abs(px - ox) < 85 * pixel_x
                    and abs(py - oy) < 28 * pixel_y
                    for ox, oy in used_positions
                ):
                    continue

                if any(
                    abs(px - source[0]) < 65 * pixel_x
                    and abs(py - source[1]) < 45 * pixel_y
                    for source in self.positions
                ):
                    continue

                label.setText(f"{level:+.3g} V")
                label.setPos(px, py)
                label.show()

                used_positions.append((px, py))
                break

        self.potential_cache_key = key

        self.potential_scale_text = (
            f"Potential scale: {-limit:.3g} V"
            f"  |  0 V  |  +{limit:.3g} V"
        )
        self.color_label.setText(self.potential_scale_text)

    def update_field(self, fast=False):
        start = time.perf_counter()

        mode = self.view_mode.currentText()

        show_field = mode in [
            "Electric Field", "Combined"
        ]

        show_potential = mode in [
            "Equipotential", "Combined"
        ]

        self.field_scale.setVisible(show_field)
        self.voltage_scale.setVisible(show_potential)

        self.potential_image.setVisible(show_potential)

        if not show_potential:
            for label in self.potential_labels:
                label.hide()

        ready = not fast and self.field_cache_key == self.cache_key()
        self.field_image.setVisible(show_field and not fast)
        self.vector_preview.setVisible(
            show_field and fast and not ready
        )
        if show_field and not ready:
            self.update_vector_preview()
            if not fast:
                self.update_streamlines()

        if show_potential:
            self.update_potential(fast)

        if mode == "Electric Field":
            self.color_label.setText(
                "|E|: 0.001 (blue) → 1000 (red) N/C · fixed log scale"
            )

        elif mode == "Combined":
            self.color_label.setText(
                "|E|: 0.001–1000 N/C (log) | Red: +V | Blue: −V"
            )

        self.field_dirty = False

        self.last_field_update = time.perf_counter()

        if fast or not show_field:
            self.render_time = (time.perf_counter() - start) * 1000

        self.update_probe()
        self.update_performance_label()

    def update_sources(self):
        colors = [
            "#ff4757" if charge > 0
            else "#38bdf8" if charge < 0
            else "#888888"
            for charge in self.charges
        ]

        self.source_markers.setData(
            x=self.positions[:, 0],
            y=self.positions[:, 1],
            brush=[pg.mkBrush(color) for color in colors]
        )

        if self.selected_charge is None:
            self.selection_marker.setData([], [])
        else:
            position = self.positions[self.selected_charge]

            self.selection_marker.setData(
                [position[0]], [position[1]]
            )

        while len(self.source_labels) > len(self.charges):
            label = self.source_labels.pop()
            self.plot.removeItem(label)

        while len(self.source_labels) < len(self.charges):
            label = pg.TextItem(
                anchor=(0.5, 1.5),
                fill=pg.mkBrush(13, 17, 23, 220)
            )

            label.setZValue(12)
            self.plot.addItem(label)
            self.source_labels.append(label)

        for label, charge, position, color in zip(
            self.source_labels,
            self.charges,
            self.positions,
            colors
        ):
            label.setText(
                f"{charge * 1e9:+.2f} nC",
                color=color
            )

            label.setPos(position[0], position[1])

    def find_charge(self, x, y):
        if not len(self.positions):
            return None

        point = np.array([x, y])

        distances = np.linalg.norm(
            self.positions - point, axis=1
        )

        nearest = np.argmin(distances)

        pixel_size = max(self.view.viewPixelSize())

        if distances[nearest] <= pixel_size * 15:
            return int(nearest)

        return None

    def sync_source_inputs(self):
        enabled = self.selected_charge is not None

        for widget in [
            self.source_x,
            self.source_y,
            self.source_q
        ]:
            widget.setEnabled(enabled)

        if not enabled:
            return

        index = self.selected_charge

        self.source_x.setValue(self.positions[index, 0])
        self.source_y.setValue(self.positions[index, 1])
        self.source_q.setValue(self.charges[index] * 1e9)

    def apply_source(self):
        if self.selected_charge is None:
            return

        self.pause_particle("Source charge modified")

        index = self.selected_charge

        self.positions[index] = [
            self.source_x.value(),
            self.source_y.value()
        ]

        self.charges[index] = (
            self.source_q.value() * 1e-9
        )

        self.invalidate_cache()
        self.expand_domain(self.positions[index])
        self.update_sources()
        self.update_field()
        self.update_particle_data()

    def begin_drag(self, index):
        self.selected_charge = index
        self.dragging = True

        self.pause_particle("Moving source charge")

        self.sync_source_inputs()
        self.update_sources()
        self.update_field(fast=True)

    def move_charge(self, index, x, y):
        self.positions[index] = [x, y]

        self.field_dirty = True
        self.invalidate_cache()

        self.update_sources()

    def end_drag(self):
        self.dragging = False

        self.sync_source_inputs()

        if self.selected_charge is not None:
            self.expand_domain(
                self.positions[self.selected_charge]
            )

        self.update_field()
        self.update_particle_data()
        self.set_status("Source charge moved")

    def add_charge(self, charge):
        self.pause_particle("Source charge added")

        position = np.array([0.0, 0.0])

        for _ in range(100):
            if not len(self.positions):
                break

            distances = np.linalg.norm(
                self.positions - position, axis=1
            )

            if np.all(distances > 0.5):
                break

            position = np.random.uniform(
                -self.domain * 0.5,
                self.domain * 0.5,
                size=2
            )

        self.charges = np.append(
            self.charges, charge
        )

        self.positions = np.vstack([
            self.positions, position
        ])

        self.selected_charge = len(self.charges) - 1

        self.invalidate_cache()
        self.sync_source_inputs()
        self.update_sources()
        self.update_field()
        self.update_particle_data()

    def remove_charge(self):
        if self.selected_charge is None:
            return

        self.pause_particle("Source charge removed")

        self.charges = np.delete(
            self.charges, self.selected_charge
        )

        self.positions = np.delete(
            self.positions,
            self.selected_charge,
            axis=0
        )

        if len(self.charges):
            self.selected_charge = min(
                self.selected_charge,
                len(self.charges) - 1
            )
        else:
            self.selected_charge = None

        self.invalidate_cache()
        self.sync_source_inputs()
        self.update_sources()
        self.update_field()
        self.update_particle_data()

    def change_view(self, mode):
        self.update_field(fast=self.dragging)

    def fit_domain(self):
        self.plot.setRange(
            xRange=(-self.domain, self.domain),
            yRange=(-self.domain, self.domain),
            padding=0
        )

    def expand_domain(self, position):
        distance = np.max(np.abs(position))

        if not np.isfinite(distance):
            return False

        if distance <= self.domain * 0.85:
            return False

        self.domain = max(
            self.domain * 1.5,
            distance * 1.25
        )

        self.invalidate_cache()
        self.fit_domain()

        return True

    def on_plot_click(self, event):
        if not self.view.sceneBoundingRect().contains(
            event.scenePos()
        ):
            return

        point = self.view.mapSceneToView(
            event.scenePos()
        )

        x = point.x()
        y = point.y()

        if event.button() == QtCore.Qt.MouseButton.RightButton:
            self.probe_point = np.array([x, y])
            self.update_probe()
            event.accept()
            return

        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return

        if self.placing_particle:
            self.particle_x.setValue(x)
            self.particle_y.setValue(y)

            self.create_particle()

            event.accept()
            return

        index = self.find_charge(x, y)

        if index is not None:
            self.selected_charge = index
            self.sync_source_inputs()
            self.update_sources()

    def update_probe(self):
        if self.probe_point is None:
            self.probe_item.setData([], [])
            self.probe_vector.setData([], [])

            self.probe_label.setText(
                "Right-click to place probe"
            )

            return

        x, y = self.probe_point

        self.probe_item.setData([x], [y])

        try:
            field, magnitude, potential = (
                calculate_probe_values(
                    self.charges,
                    self.positions,
                    self.probe_point
                )
            )

            self.probe_label.setText(
                f"x = {x:.4f} m\n"
                f"y = {y:.4f} m\n\n"
                f"Ex = {field[0]:.4g} N/C\n"
                f"Ey = {field[1]:.4g} N/C\n"
                f"|E| = {magnitude:.4g} N/C\n"
                f"V = {potential:.4g} V"
            )

            if magnitude > 0:
                xmin, xmax, ymin, ymax = self.visible_bounds()

                span = min(
                    xmax - xmin, ymax - ymin
                )

                direction = field / magnitude

                end = (
                    self.probe_point
                    + direction * span * 0.07
                )

                arrows = self.create_arrow_segments(
                    end[None, :],
                    direction[None, :],
                    span * 0.015
                )

                coordinates = np.vstack([
                    self.probe_point,
                    end,
                    [np.nan, np.nan],
                    arrows
                ])

                self.probe_vector.setData(
                    coordinates[:, 0],
                    coordinates[:, 1],
                    connect="finite"
                )
            else:
                self.probe_vector.setData([], [])

        except ValueError:
            self.probe_vector.setData([], [])

            self.probe_label.setText(
                "Undefined at point charge"
            )

    def clear_probe(self):
        self.probe_point = None
        self.update_probe()

    def apply_particle_parameters(self):
        if self.particle is None:
            self.set_status(
                "Place the particle on the graph first."
            )
            return

        self.create_particle()

    def remove_particle(self):
        self.pause_particle("Particle removed")
        self.particle = None
        self.placing_particle = False
        self.update_particle_graphics()
        self.update_particle_data()
        self.start_button.setEnabled(False)

    def place_particle(self):
        self.pause_particle(
            "Click the plot to place particle"
        )

        self.placing_particle = True

    def create_particle(self):
        position = np.array([
            self.particle_x.value(),
            self.particle_y.value()
        ])

        velocity = np.array([
            self.particle_vx.value(),
            self.particle_vy.value()
        ])

        active_positions = self.positions[
            self.charges != 0
        ]

        distances = np.linalg.norm(
            active_positions - position, axis=1
        )

        if np.any(distances < 0.08):
            self.set_status(
                "Particle too close to source charge"
            )
            return False

        self.particle = ParticleSimulator(
            position=position,
            velocity=velocity,
            particle_charge=self.particle_q.value() * 1e-9,
            particle_mass=self.particle_mass.value() * 1e-9,
            dt=0.001,
            method=self.integrator.currentText()
        )

        self.placing_particle = False

        self.start_button.setEnabled(True)
        self.start_button.setText("Start Simulation")

        if self.expand_domain(position):
            self.update_field()

        self.update_particle_graphics()
        self.update_particle_data()
        self.set_status("Ready")

        return True

    def pause_particle(self, status="Paused"):
        if self.particle is not None:
            self.particle.pause()

        self.start_button.setText("Start Simulation")
        self.set_status(status)

    def toggle_particle(self):
        if self.particle is None:
            self.set_status(
                "Place a test particle on the graph first."
            )
            return

        if self.particle.running:
            self.pause_particle()
            self.update_particle_data()
        else:
            self.placing_particle = False

            self.particle.start()

            self.start_button.setText("Pause Simulation")

            self.set_status("Running")

            self.frame_count = 0
            self.last_fps_update = time.perf_counter()

    def reset_particle(self):
        if self.particle is None:
            return

        self.particle.reset()
        self.pause_particle("Ready")

        self.update_particle_graphics()
        self.update_particle_data()

    def change_integrator(self, method):
        if self.particle is not None:
            self.pause_particle(
                f"Integrator changed to {method}"
            )

            self.particle.method = method
            self.update_particle_data()

    def update_particle_graphics(self):
        if self.particle is None:
            self.particle_item.setData([], [])
            self.trajectory_item.setData([], [])
            return

        position = self.particle.get_position()

        self.particle_item.setData(
            [position[0]], [position[1]]
        )

        history = self.particle.trajectory

        stride = max(
            1, (len(history) + 2999) // 3000
        )

        trajectory = np.asarray(history[::stride])

        if (len(history) - 1) % stride:
            trajectory = np.vstack([
                trajectory, position
            ])

        self.trajectory_item.setData(
            trajectory[:, 0],
            trajectory[:, 1]
        )

    def update_particle_data(self):
        if self.particle is None:
            self.data_label.setText("No test particle placed.")
            return

        position = self.particle.get_position()
        velocity = self.particle.get_velocity()

        try:
            kinetic, potential, total = (
                self.particle.get_energy(
                    self.charges,
                    self.positions
                )
            )

            energy = (
                f"K = {kinetic:.3e} J\n"
                f"U = {potential:.3e} J\n"
                f"E = {total:.3e} J"
            )

        except ValueError:
            energy = "Energy undefined"

        self.data_label.setText(
            f"Method: {self.particle.method}\n\n"
            f"t  = {self.particle.time:.3f} s\n"
            f"x  = {position[0]:.4f} m\n"
            f"y  = {position[1]:.4f} m\n"
            f"vx = {velocity[0]:.4f} m/s\n"
            f"vy = {velocity[1]:.4f} m/s\n\n"
            f"{energy}"
        )

    def update_performance_label(self):
        self.performance_label.setText(
            f"Update FPS: {self.fps:.1f}\n"
            f"Physics: {self.physics_time:.2f} ms\n"
            f"Field update: {self.render_time:.2f} ms"
        )

    def update_dashboard(self):
        if self.particle is None:
            self.dashboard.setText(
                "NO PARTICLE | Select Place Particle on Graph"
            )
            return

        particle = self.particle
        position = particle.get_position()
        velocity = particle.get_velocity()

        if particle.running:
            state = "RUNNING"
            color = "#a3e635"
        elif particle.time > 0:
            state = "PAUSED"
            color = "#facc15"
        else:
            state = "READY"
            color = "#38bdf8"

        energy_text = ""

        try:
            k, u, e = particle.get_energy(
                self.charges, self.positions
            )
            energy_text = (
                f" | K={k:.3e} J"
                f" | U={u:.3e} J"
                f" | E={e:.3e} J"
            )
        except ValueError:
            pass

        self.dashboard.setText(
            f'<span style="color:{color};">'
            f'<b>{state}</b></span>'
            f' | t = {particle.time:.3f} s<br>'
            f'x={position[0]:.3f} m'
            f' | y={position[1]:.3f} m'
            f' | vx={velocity[0]:.3f} m/s'
            f' | vy={velocity[1]:.3f} m/s'
            f'<br>{energy_text}'
        )

    def update_simulation(self):
        self.poll_render()

        if time.perf_counter() - getattr(
            self, "_dashboard_time", 0
        ) >= 0.1:
            self.update_dashboard()
            self._dashboard_time = time.perf_counter()
        now = time.perf_counter()

        if self.dragging:
            if (
                self.field_dirty
                and now - self.last_field_update >= 1 / 30
            ):
                self.update_field(fast=True)

            return

        if self.particle is None:
            return

        if not self.particle.running:
            return

        start = time.perf_counter()

        active_positions = self.positions[
            self.charges != 0
        ]

        for _ in range(10):
            position = self.particle.get_position()

            distances = np.linalg.norm(
                active_positions - position,
                axis=1
            )

            if np.any(distances < 0.08):
                self.pause_particle(
                    "Near point charge: stopped"
                )
                break

            previous_state = self.particle.state.copy()
            previous_time = self.particle.time

            previous_length = len(
                self.particle.trajectory
            )

            try:
                self.particle.step(
                    self.charges,
                    self.positions
                )

                if not np.all(
                    np.isfinite(self.particle.state)
                ):
                    raise FloatingPointError()

            except (ValueError, FloatingPointError):
                self.particle.state = previous_state
                self.particle.time = previous_time

                del self.particle.trajectory[
                    previous_length:
                ]

                self.pause_particle(
                    "Numerical singularity: stopped"
                )

                break

        self.physics_time = (
            time.perf_counter() - start
        ) * 1000


        self.update_particle_graphics()

        self.frame_count += 1

        elapsed = now - self.last_fps_update

        if elapsed >= 1:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_fps_update = now

        if (
            now - self.last_text_update >= 0.1
            or not self.particle.running
        ):
            self.update_particle_data()
            self.update_performance_label()
            self.last_text_update = now

    def reset_all(self):
        self.pause_particle("Ready")

        self.charges = np.array([5e-9, -5e-9])

        self.positions = np.array([
            [-2.0, 0.0],
            [2.0, 0.0]
        ])

        self.selected_charge = 0
        self.domain = 5.0

        self.particle = None
        self.probe_point = None

        self.dragging = False
        self.placing_particle = False
        self.field_dirty = False

        self.fps = 0.0
        self.physics_time = 0.0

        self.particle_x.setValue(0)
        self.particle_y.setValue(2)

        self.particle_vx.setValue(0)
        self.particle_vy.setValue(1)

        self.particle_q.setValue(1)
        self.particle_mass.setValue(1)

        self.invalidate_cache()

        self.fit_domain()
        self.sync_source_inputs()

        self.update_sources()
        self.update_field()

        self.update_particle_graphics()
        self.update_particle_data()
        self.update_performance_label()
        self.start_button.setEnabled(False)


def run_interactive_simulator():
    app = pg.mkQApp("Electric Field Simulator")

    window = ElectricFieldSimulator()
    window.showMaximized()

    app.exec()


if __name__ == "__main__":
    run_interactive_simulator()