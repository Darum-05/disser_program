"""Окно вычислительных экспериментов для модели движущегося полотна."""
import re
import threading
from pathlib import Path
from zipfile import BadZipFile

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter, QTabWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from experiments import MODES, STATUSES, Settings, make_plan, run_study, summary_row
from exports import export_bundle, save_figure, settings_from_file
from research_plots import ARRAY_VIEWS, LABELS, number, render, views


LABEL = {
    "T":"Основное время T", "R":"Основной радиус R", "nx":"Узлы по длине Nx",
    "nt":"Узлы по времени Nt", "tol":"Допуск", "limit":"Лимит шагов",
    "length":"Длина ℓ", "v0":"Скорость полотна v₀", "c":"Скорость c",
    "D":"Жёсткость D", "m":"Линейная плотность m", "A0":"Амплитуда A₀",
    "radii":"Радиусы R", "times":"Горизонты T", "profiles":"R для профилей",
    "time_radius":"R для серии по T", "speeds":"Скорости v₀", "meshes":"Сетки Nx",
}
SERIES = {
    "article":("profiles","radii","times","time_radius"), "radius":("radii",),
    "time":("times",), "speed":("speeds",), "map":("radii","times"),
    "mesh":("meshes",), "exact":("meshes",),
}
BASE = ("T","R","nx","nt","tol","limit")
MATERIAL = ("length","v0","c","D","m","A0")
LISTS = ("radii","times","profiles","meshes","speeds")
COLUMNS = {"T":"T", "R":"R", "v0":"v₀", "nx":"Nx", "nt":"Nt", "ds":"Δs", "dt":"Δt",
           "J_free":"J свободное", "J_final":"J конечное", "reduction_pct":"Снижение, %",
           "norm_x":"‖x‖", "norm_v":"‖xₜ‖", "norm_x_free":"‖x своб.‖", "norm_v_free":"‖xₜ своб.‖",
           "norm_u":"‖u‖", "steps":"Шаги", "residual":"Проекц. невязка", "threshold":"Порог",
           "status":"Остановка", "error_x":"Ошибка x, L²", "error_v":"Ошибка скорости, L²"}


def convert(key, text):
    text = text.strip()
    if key in LISTS:
        parts = [v for v in re.split(r"[;\s]+", text) if v]
        if not parts:
            raise ValueError(f"Заполните поле «{LABEL[key]}».")
        return tuple(int(v) if key=="meshes" else float(v.replace(",",".")) for v in parts)
    return int(text) if key in ("nx","nt","limit") else float(text.replace(",","."))


def display_value(value):
    if isinstance(value, (tuple, list)):
        return "; ".join(display_value(v) for v in value)
    return str(value).replace(".", ",")


class Cancelled(Exception):
    pass


class StudyThread(QThread):
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    progress = pyqtSignal(int, str)

    def __init__(self, plan, solver, forward, parent=None):
        super().__init__(parent)
        self.plan, self.solver, self.forward = plan, solver, forward
        self.stop = threading.Event()

    def check(self):
        if self.stop.is_set():
            raise Cancelled()

    def run(self):
        try:
            study = run_study(self.plan, self.solver, self.forward, self.progress.emit, self.check)
        except Cancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__} · {exc}")
        else:
            self.completed.emit(study)


def header(text):
    label = QLabel(text)
    label.setObjectName("sectionTitle")
    return label


class ResearchPage(QWidget):
    status_changed = pyqtSignal(str)

    def __init__(self, solver, forward, parent=None):
        super().__init__(parent)
        self.solver, self.forward = solver, forward
        self.study = self.job = None
        self.cached_index = self.cached_fields = None
        self.edits, self.form_labels = {}, {}
        self.building = True
        self.animation = QTimer(self)
        self.animation.setInterval(90)
        self.animation.timeout.connect(self.advance_frame)
        root = QHBoxLayout(self)
        root.setContentsMargins(5,5,5,5)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)
        splitter.addWidget(self.sidebar())
        splitter.addWidget(self.results_panel())
        splitter.setSizes([300, 850])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self.populate(Settings())
        self.show_placeholder()
        self.change_busy(False)
        self.building = False
        self.edit_changed()

    def sidebar(self):
        side = QWidget()
        side.setMinimumWidth(248)
        side.setMaximumWidth(400)
        box = QVBoxLayout(side)
        box.setContentsMargins(10,8,12,8)
        box.addWidget(header("План эксперимента"))
        self.mode = QComboBox()
        self.mode.setAccessibleName("Режим эксперимента")
        for key, label in MODES.items():
            self.mode.addItem(label, key)
        self.mode.currentIndexChanged.connect(self.mode_changed)
        box.addWidget(self.mode)
        self.inputs = QTabWidget()
        box.addWidget(self.inputs,1)
        series_order = ("profiles","radii","times","time_radius","speeds","meshes")
        for title, keys in (("Режим и сетка", series_order + BASE), ("Полотно", MATERIAL)):
            pane = QWidget()
            body = QVBoxLayout(pane)
            body.setContentsMargins(7,12,7,8)
            form = QFormLayout()
            form.setContentsMargins(0,0,0,0)
            form.setVerticalSpacing(0)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            for key in keys:
                widget = QLineEdit()
                widget.setStyleSheet("QLineEdit { margin-top: 2px; margin-bottom: 5px; }")
                widget.setMinimumWidth(70)
                widget.setAccessibleName(LABEL[key])
                widget.textChanged.connect(self.edit_changed)
                self.edits[key] = widget
                label = QLabel(LABEL[key])
                label.setContentsMargins(0,3,0,2)
                label.setBuddy(widget)
                self.form_labels[key] = label
                if key in LISTS:
                    form.addRow(label)
                    form.addRow(widget)
                else:
                    form.addRow(label, widget)
            body.addLayout(form)
            if title == "Режим и сетка":
                self.help_text = QLabel()
                self.help_text.setObjectName("muted")
                self.help_text.setWordWrap(True)
                body.addWidget(self.help_text)
            else:
                lbl = QLabel("Для управления задан полиномиальный начальный профиль. Начальная скорость и цели равны нулю. В проверке точного решения данные задаёт аналитическая функция.")
                lbl.setObjectName("muted")
                lbl.setWordWrap(True)
                body.addWidget(lbl)
            body.addStretch()
            sc = QScrollArea()
            sc.setFrameShape(QFrame.NoFrame)
            sc.setWidgetResizable(True)
            sc.setWidget(pane)
            self.inputs.addTab(sc, title)
        settings_row = QHBoxLayout()
        self.defaults = QPushButton("Настройки статьи")
        self.defaults.setToolTip("Восстановить модель и серии для трёх рисунков статьи")
        self.defaults.clicked.connect(lambda: self.populate(Settings()))
        self.load_button = QPushButton("Открыть…")
        self.load_button.setToolTip("Загрузить настройки из ZIP или settings.json")
        self.load_button.clicked.connect(self.load_settings)
        settings_row.addWidget(self.defaults)
        settings_row.addWidget(self.load_button)
        box.addLayout(settings_row)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.preview.setObjectName("muted")
        box.addWidget(self.preview)
        line = QHBoxLayout()
        self.go = QPushButton("Рассчитать")
        self.go.setObjectName("primary")
        self.go.clicked.connect(self.start)
        self.cancel_button = QPushButton("Остановить")
        self.cancel_button.clicked.connect(self.cancel)
        line.addWidget(self.go,2)
        line.addWidget(self.cancel_button,1)
        box.addLayout(line)
        self.progress = QProgressBar()
        self.progress.setRange(0,100)
        self.progress.setFixedHeight(14)
        box.addWidget(self.progress)
        return side

    def results_panel(self):
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(10,8,12,8)
        layout.addWidget(header("Результаты"))
        selectors = QGridLayout()
        selectors.addWidget(QLabel("График"),0,0)
        selectors.addWidget(QLabel("Расчёт для просмотра"),0,1)
        self.view = QComboBox()
        self.case = QComboBox()
        self.view.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.case.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        selectors.addWidget(self.view,1,0)
        selectors.addWidget(self.case,1,1)
        selectors.setColumnStretch(0,5)
        selectors.setColumnStretch(1,4)
        layout.addLayout(selectors)
        self.view.currentIndexChanged.connect(self.redraw)
        self.case.currentIndexChanged.connect(self.choose_case)
        self.details = QLabel("Результаты появятся после расчёта.")
        self.details.setObjectName("metrics")
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.tabs = QTabWidget()
        plot_widget = QWidget()
        plot = QVBoxLayout(plot_widget)
        plot.setContentsMargins(0,0,0,0)
        self.fig = Figure(figsize=(8,4.4), facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        plot.addWidget(self.canvas,1)
        self.timeline = QWidget()
        controls = QHBoxLayout(self.timeline)
        controls.setContentsMargins(6,1,8,1)
        self.play = QPushButton("Пуск")
        self.play.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("Момент времени")
        self.slider.valueChanged.connect(self.update_frame)
        self.time_label = QLabel()
        controls.addWidget(self.play)
        controls.addWidget(self.slider,1)
        controls.addWidget(self.time_label)
        plot.addWidget(self.timeline)
        self.timeline.hide()
        self.toolbar = NavigationToolbar2QT(self.canvas, plot_widget)
        plot.addWidget(self.toolbar)
        self.tabs.addTab(plot_widget,"График")
        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.table_selected)
        self.tabs.addTab(self.table,"Таблица расчётов")
        self.tabs.currentChanged.connect(self.stop_animation)
        layout.addWidget(self.tabs,1)
        bar = QHBoxLayout()
        self.state = QLabel("Ожидание расчёта")
        self.state.setObjectName("muted")
        self.state.setWordWrap(True)
        bar.addWidget(self.state,1)
        self.save_button = QPushButton("Сохранить рисунок…")
        self.save_button.clicked.connect(self.save_plot)
        self.package_button = QPushButton("Экспорт серии…")
        self.package_button.clicked.connect(self.save_series)
        bar.addWidget(self.save_button)
        bar.addWidget(self.package_button)
        layout.addLayout(bar)
        return pane

    def show_placeholder(self):
        self.fig.clear()
        self.fig.text(0.5,0.53,"Выберите режим и нажмите «Рассчитать».",
                      color="#536976",ha="center",va="center",fontsize=12)
        self.canvas.draw_idle()

    def populate(self, p):
        self.building = True
        self.mode.setCurrentIndex(self.mode.findData(p.mode))
        for key, widget in self.edits.items():
            widget.setText(display_value(getattr(p, key)))
            widget.setCursorPosition(0)
        self.building = False
        self.mode_changed()

    def mode_changed(self):
        if self.building:
            return
        mode = self.mode.currentData()
        used = set(BASE+MATERIAL+SERIES.get(mode,()))
        if mode in ("map", "radius"):
            used.discard("R")
        if mode == "exact":
            used.difference_update(("R","tol","limit"))
        for key in self.edits:
            self.edits[key].setVisible(key in used)
            self.form_labels[key].setVisible(key in used)
        self.used = used
        text = "В списках разделяйте числа точкой с запятой или пробелом. Запятая служит десятичным знаком."
        if mode in ("time","article","map","mesh"):
            text += " Пара T, Nt задаёт опорный шаг времени. Таблица содержит фактический Δt."
        if mode == "exact":
            text += " Проверка прямой задачи: x = A₀ P(s/ℓ)[cos(2t) + 0,3 sin(2t)]."
        self.help_text.setText(text if mode!="single" else "Данные задаются на интервалах [0, ℓ] и [0, T].")
        self.edit_changed()

    def settings(self):
        kw = {"mode": self.mode.currentData()}
        for key in self.used:
            try:
                kw[key] = convert(key, self.edits[key].text())
            except (ValueError, OverflowError):
                raise ValueError(f"Проверьте поле «{LABEL[key]}». Для списка используйте точку с запятой.") from None
        return Settings(**kw)

    def edit_changed(self):
        if self.building or not hasattr(self,"used"):
            return
        try:
            p = self.settings()
            n = len(make_plan(p).cases)
        except (ValueError, OverflowError) as exc:
            self.preview.setText(str(exc))
            self.go.setEnabled(False)
            return
        self.preview.setText(f"Вариантов для расчёта: {n}.")
        self.go.setEnabled(self.job is None)
        if self.study and self.job is None:
            self.state.setText("Показан предыдущий расчёт. Изменения применятся при запуске."
                               if p != self.study.plan.settings else self.completion_text())

    def change_busy(self, busy):
        for widget in (self.mode,self.inputs,self.defaults,self.load_button):
            widget.setEnabled(not busy)
        self.go.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.progress.setVisible(busy)
        for widget in (self.save_button,self.package_button):
            widget.setEnabled(self.study is not None and not busy)
        if not busy:
            self.edit_changed()

    def start(self):
        if self.job is not None:
            return
        try:
            plan = make_plan(self.settings())
        except ValueError as exc:
            self.preview.setText(str(exc))
            return
        self.job = StudyThread(plan, self.solver, self.forward, self)
        self.job.progress.connect(self.progress_update)
        self.job.completed.connect(self.on_completed)
        self.job.cancelled.connect(lambda: self.job_message("Расчёт остановлен пользователем."))
        self.job.failed.connect(lambda msg: self.job_message("Ошибка расчёта. " + msg))
        self.job.finished.connect(self.finished)
        self.last_message = ""
        self.change_busy(True)
        self.progress.setValue(0)
        self.progress_update(0,"Выполняется расчёт…")
        self.job.start()

    def progress_update(self, percent, msg):
        if self.job is not None and not self.job.stop.is_set():
            self.progress.setValue(percent)
            self.state.setText(msg)

    def job_message(self, msg):
        self.last_message = msg
        self.state.setText(msg)
        self.status_changed.emit(msg)

    def cancel(self):
        if self.job is not None:
            self.job.stop.set()
            self.cancel_button.setEnabled(False)
            self.state.setText("Завершение текущего шага…")

    def completion_text(self):
        if self.study is None:
            return ""
        missed = sum(r.metrics["status"] not in ("converged","reference") for r in self.study.records)
        msg = f"Завершено расчётов: {len(self.study.records)}."
        return msg + (f" Порог не достигнут в {missed}." if missed else "")

    def on_completed(self, study):
        if self.job.stop.is_set():
            study.close()
            self.job_message("Расчёт остановлен пользователем.")
            return
        previous = self.study
        self.study = study
        self.cached_fields = self.cached_index = None
        if previous is not None:
            previous.close()
        self.building = True
        self.view.clear()
        for key in views(study.plan.settings.mode):
            title = LABELS[key]
            if study.plan.settings.mode == "article" and key in ("profiles","parameters","algorithm"):
                num = ("profiles","parameters","algorithm").index(key)+1
                title = f"Рис. {num} · {title}"
            self.view.addItem(title,key)
        self.case.clear()
        for i,r in enumerate(study.records):
            k = r.case
            radius = "" if k.R is None else f" · R={number(k.R)}"
            self.case.addItem(f"T={number(k.T)}{radius} · v₀={number(k.v0)} · {k.nx}×{k.nt}",i)
        self.case.setCurrentIndex(study.plan.selected)
        self.fill_table()
        self.building = False
        self.choose_case()
        self.tabs.setCurrentIndex(0)
        self.job_message(self.completion_text())

    def finished(self):
        old = self.job
        self.job = None
        old.deleteLater()
        self.change_busy(False)
        if self.last_message:
            self.state.setText(self.last_message)

    def fill_table(self):
        rows = [summary_row(self.study,r) for r in self.study.records]
        keys = ["T","R","v0","nx","nt","J_free","J_final","reduction_pct","norm_u","steps","status",
                "residual","threshold","norm_x","norm_v","norm_x_free","norm_v_free","ds","dt"]
        if self.study.plan.settings.mode == "exact":
            keys = ["T","v0","nx","nt","ds","dt","error_x","error_v","status"]
        self.table.clear()
        self.table.setColumnCount(len(keys))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels([COLUMNS[k] for k in keys])
        for row,values in enumerate(rows):
            for col,key in enumerate(keys):
                val = values[key]
                string = STATUSES[val] if key=="status" else ("—" if val is None else number(val))
                item = QTableWidgetItem(string)
                item.setToolTip(str(val))
                self.table.setItem(row,col,item)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def table_selected(self):
        if not self.building and self.table.currentRow() >= 0:
            self.case.setCurrentIndex(self.table.currentRow())

    def choose_case(self):
        if self.building or not self.study or self.case.currentIndex()<0:
            return
        i = self.case.currentIndex()
        self.slider.blockSignals(True)
        self.slider.setRange(0,self.study.records[i].case.nt-1)
        self.slider.setValue(self.slider.maximum())
        self.slider.blockSignals(False)
        self.table.blockSignals(True)
        self.table.selectRow(i)
        self.table.blockSignals(False)
        self.redraw()

    def redraw(self):
        if self.building or not self.study or self.case.currentIndex()<0:
            return
        key, i = self.view.currentData(), self.case.currentIndex()
        if key is None:
            return
        self.stop_animation()
        self.timeline.setVisible(key=="frame")
        if key in ARRAY_VIEWS and i != self.cached_index:
            self.cached_fields = self.study.arrays(i)
            self.cached_index = i
        self.chart_title = render(self.fig, self.study, key, i, self.cached_fields if i==self.cached_index else None,
                                  frame=self.slider.value())
        if key=="frame":
            self.time_label.setText(f"t = {number(self.cached_fields['t'][self.slider.value()])}")
        self.toolbar.update()
        self.canvas.draw_idle()
        rec = self.study.records[i]
        m = rec.metrics
        if rec.case.R is None:
            self.details.setText(f"Ошибки выбранной сетки     Отклонение  {number(m['error_x'])}     Скорость  {number(m['error_v'])}")
        else:
            pct = number(m["reduction_pct"])+" %" if m["reduction_pct"] is not None else "— (J₀ = 0)"
            self.details.setText(f"Выбранный расчёт    J = {number(m['J_final'])}     Снижение  {pct}     "
                                 f"‖u‖ = {number(m['norm_u'])}     {STATUSES[m['status']]}")
        self.toolbar.setVisible(True)

    def update_frame(self, value):
        if self.view.currentData() != "frame" or self.cached_fields is None or self.building:
            return
        for ax, key in zip(self.fig.axes, ("x","v")):
            ax.lines[0].set_ydata(self.cached_fields["free_"+key][:,value])
            ax.lines[1].set_ydata(self.cached_fields[key][:,value])
        current = f"t = {number(self.cached_fields['t'][value])}"
        self.time_label.setText(current)
        heading = self.chart_title
        heading.set_text(re.sub(r"t = [^ ·\n]+",current,heading.get_text(),count=1))
        self.canvas.draw_idle()

    def toggle_play(self):
        if self.animation.isActive():
            self.stop_animation()
            return
        if self.slider.value() == self.slider.maximum():
            self.slider.setValue(0)
        self.play.setText("Пауза")
        self.animation.start()

    def stop_animation(self):
        self.animation.stop()
        self.play.setText("Пуск")

    def advance_frame(self):
        last = self.slider.maximum()
        self.slider.setValue(min(last, self.slider.value()+max(1,(last+119)//120)))
        if self.slider.value() == last:
            self.stop_animation()

    def hideEvent(self, event):
        self.stop_animation()
        super().hideEvent(event)

    def load_settings(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Открыть настройки эксперимента", "",
                                                  "Эксперименты (*.zip *.json)")
        if filename:
            try:
                self.populate(settings_from_file(filename))
            except (ValueError, OSError, TypeError, KeyError, ArithmeticError, BadZipFile) as exc:
                QMessageBox.warning(self,"Настройки",str(exc))

    def export(self, bundle):
        if not self.study:
            return
        key, index = self.view.currentData(), self.case.currentIndex()
        self.stop_animation()
        name = "experiment.zip" if bundle else f"{key}.png"
        choices = "Архив (*.zip)" if bundle else "PNG 350 dpi (*.png);;Векторный PDF (*.pdf);;Векторный SVG (*.svg)"
        filename, fmt = QFileDialog.getSaveFileName(self, "Экспорт серии" if bundle else "Сохранить рисунок",name,choices)
        if not filename:
            return
        path = Path(filename)
        allowed = (".zip",) if bundle else (".png",".pdf",".svg")
        if path.suffix.lower() not in allowed:
            ext = next((e for e in allowed if "*"+e in fmt),allowed[0])
            path = Path(str(path)+ext)
            if path.exists() and QMessageBox.question(self,"Заменить файл?",str(path)) != QMessageBox.Yes:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            (export_bundle if bundle else save_figure)(path,self.study,key,index,frame=self.slider.value())
        except Exception as exc:
            self.state.setText(f"Ошибка сохранения. {exc}")
        else:
            self.state.setText(f"Сохранено: {path.name}")
        finally:
            QApplication.restoreOverrideCursor()

    def save_plot(self):
        self.export(False)

    def save_series(self):
        self.export(True)
