import json
import numpy as np
from collections import Counter

from PyQt6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)
from PyQt6.QtCore import Qt
from app.file_widget import FileWidget
from core.make_tree import make_tree
from app.dialogs import critical
from app.select_widget import SelectWindow
from core.data_calculation import (
    calculate_composition_data,
    calculate_new_composition_data,
    calculate_raw_data,
)
from app.graph import create_graph_canvases
from app.phase_diagram import PhaseDiagramWindow
from core.add_file import AddFile
from core.input_schema import _normalized_thermal

class MainWidget(QWidget):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.initsystem()
        self.initUI()

    def initsystem(self):
        self.filelist = []
        self.records_by_file = []
        self.data = {}
        self.composition = {}
        self.property = ""
        self.material = ""
        return


    def initUI(self):
        self.setWindowTitle('Main Window')
        self.setGeometry(100, 100, 800, 600)
        self.main_layout = QVBoxLayout()
        self.topUI()
        self.downUI()
        self.setLayout(self.main_layout)

    def topUI(self):
        layout = QHBoxLayout()

        btn1 = QPushButton('file', self)
        btn1.clicked.connect(self.open_file_dialog)
        layout.addWidget(btn1)

        btn2 = QPushButton('select', self)
        btn2.clicked.connect(self.select_item)
        layout.addWidget(btn2)

        save_state_btn = QPushButton('save state', self)
        save_state_btn.clicked.connect(self.save_state)
        layout.addWidget(save_state_btn)

        load_state_btn = QPushButton('load state', self)
        load_state_btn.clicked.connect(self.load_state)
        layout.addWidget(load_state_btn)

        layout.addStretch()

        self.phase_button = QPushButton('phase diagram', self)
        self.phase_button.clicked.connect(self.phase_diagram)
        layout.addWidget(self.phase_button)
        self.phase_button.setVisible(False)

        self.select_combobox = QComboBox(self)
        self.select_combobox.addItems(['raw data', "composition", "new composition"])
        self.select_combobox.currentIndexChanged.connect(self.on_select_changed)
        self.select_combobox.setCurrentIndex(0)
        layout.addWidget(self.select_combobox)

        btn3 = QPushButton('run', self)
        btn3.clicked.connect(self.run_action)
        layout.addWidget(btn3)

        btn4 = QPushButton('export', self)
        btn4.clicked.connect(self.export_data)
        layout.addWidget(btn4)

        self.main_layout.addLayout(layout)

    def downUI(self):
        downlayout = QVBoxLayout()

        temperature_layout = QHBoxLayout()

        temperature_label = QLabel("Temperature Range(K):")
        temperature_layout.addWidget(temperature_label)
        self.mintemperature_input = QLineEdit()
        self.mintemperature_input.setPlaceholderText("Min Temperature")
        temperature_layout.addWidget(self.mintemperature_input)
        temperature_layout.addWidget(QLabel("to"))
        self.maxtemperature_input = QLineEdit()
        self.maxtemperature_input.setPlaceholderText("Max Temperature")
        temperature_layout.addWidget(self.maxtemperature_input)
        self.step_input = QLineEdit()
        self.step_input.setPlaceholderText("Step (auto)")
        temperature_layout.addWidget(self.step_input)
        temperature_layout.addStretch()

        downlayout.addLayout(temperature_layout)

        self.graph_scroll_area = QScrollArea()
        self.graph_scroll_area.setWidgetResizable(True)

        self.graph_container = QWidget()
        self.graph_layout = QVBoxLayout(self.graph_container)

        self.empty_label = QLabel("Graph will be displayed here")
        self.empty_label.setMinimumHeight(400)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.graph_layout.addWidget(self.empty_label)
        self.graph_layout.addStretch()

        self.graph_canvas = []

        self.graph_scroll_area.setWidget(self.graph_container)
        downlayout.addWidget(self.graph_scroll_area)
        self.main_layout.addLayout(downlayout)

    def open_file_dialog(self):
        file_dialog = FileWidget(self.filelist, self.config)
        file_dialog.show()
        if file_dialog.exec() == QDialog.DialogCode.Accepted:
            records_by_file, filelist = file_dialog.get_saved_data()
            try:
                tree = make_tree(records_by_file, self.config, filelist)
            except ValueError as e:
                critical("Data Processing Error", str(e), self)
                return
            self.records_by_file = records_by_file
            self.data = tree
            self.filelist = filelist

    def select_item(self):
        select_dialog = SelectWindow(self.data)
        if select_dialog.exec() == QDialog.DialogCode.Accepted:
            self.data = select_dialog.get_data()

    def state_records(self, data, files=None):
        files = self.filelist if files is None else files
        records = []
        for property_name, materials in data.items():
            for material, compositions in materials.items():
                for composition, correlations in compositions.items():
                    for correlation in correlations:
                        index = correlation.get("index", "")
                        try:
                            source_file = files[int(str(index).split("-", 1)[0]) - 1]
                        except (IndexError, ValueError):
                            source_file = ""
                        records.append({
                            "source_file": source_file,
                            "record_index": index,
                            "property": property_name,
                            "material": material,
                            "composition": list(composition),
                            "correlation": correlation.get("correlation"),
                            "unit": correlation.get("unit"),
                            "temperature_range": correlation.get("temperature_range"),
                            "weight": correlation.get("weight"),
                            "source_id": correlation.get("source_id", ""),
                            "experiment_id": correlation.get("experiment_id", ""),
                            "formula_id": correlation.get("formula_id", ""),
                            "raw_quality": correlation.get("raw_quality"),
                            "selected": correlation.get("selected", False),
                        })
        return records

    def state_record_key(self, record):
        fields = ("source_file", "record_index", "property", "material", "composition",
                  "correlation", "unit", "temperature_range", "weight")
        return json.dumps({field: record.get(field) for field in fields}, ensure_ascii=False, sort_keys=True)

    def source_record_key(self, record):
        fields = ("source_file", "property", "material", "composition", "correlation", "unit", "temperature_range", "weight")
        normalized = dict(record)
        try:
            thermal = _normalized_thermal({"value": record.get("correlation"),
                "temperature_range": record.get("temperature_range"), "unit": record.get("unit")})
            normalized["correlation"] = thermal["value"]
            normalized["temperature_range"] = thermal["temperature_range"]
        except (TypeError, ValueError):
            pass
        return json.dumps({field: normalized.get(field) for field in fields}, ensure_ascii=False, sort_keys=True)

    def correlations(self, data):
        for property_data in data.values():
            for material_data in property_data.values():
                for correlation_list in material_data.values():
                    yield from correlation_list

    def save_state(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save State", "", "JSON Files (*.json)")
        if not file_path:
            return
        if not file_path.lower().endswith(".json"):
            file_path += ".json"
        state = {
            "files": self.filelist,
            "records_by_file": self.records_by_file,
            "records": self.state_records(self.data, self.filelist),
            "temperature_range": [self.mintemperature_input.text(), self.maxtemperature_input.text()],
            "step": self.step_input.text(),
            "mode": self.select_combobox.currentText(),
            "composition": self.composition,
            "property": self.property,
            "material": self.material,
        }
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except (OSError, TypeError) as e:
            critical("Save State Error", str(e), self)

    def _load_state_data(self, state):
        files = state["files"]
        saved_records_by_file = state["records_by_file"]
        records = state["records"]
        if not isinstance(files, list) or not isinstance(saved_records_by_file, list) or not isinstance(records, list):
            raise ValueError("Invalid state file.")
        if len(files) != len(saved_records_by_file) or any(not isinstance(path, str) for path in files):
            raise ValueError("Invalid source file list.")
        source_records_by_file = [AddFile(path, self.config)[1] for path in files]
        source_data = make_tree(source_records_by_file, self.config, files)
        data = make_tree(saved_records_by_file, self.config, files)
        current_records = self.state_records(data, files)
        saved_keys = [self.state_record_key(record) for record in records]
        source_keys = [self.source_record_key(record) for record in self.state_records(source_data, files)]
        if Counter(self.source_record_key(record) for record in records) - Counter(source_keys):
            raise ValueError("A saved correlation is missing or has changed in the source files.")
        current_keys = [self.state_record_key(record) for record in current_records]
        if Counter(saved_keys) != Counter(current_keys):
            raise ValueError("Invalid state file.")
        selected = {}
        for record in records:
            selected.setdefault(self.state_record_key(record), []).append(record.get("selected", False))
        for record, correlation in zip(current_records, self.correlations(data)):
            correlation["selected"] = selected[self.state_record_key(record)].pop(0)

        mode = state.get("mode", "raw data")
        if self.select_combobox.findText(mode) < 0:
            raise ValueError("The saved calculation mode is not available.")
        composition = state.get("composition", {})
        property_name = state.get("property", "")
        material = state.get("material", "")
        if property_name and (property_name not in data or material not in data[property_name]):
            raise ValueError("The saved property or salt system is not available.")
        return {
            "files": files,
            "records_by_file": saved_records_by_file,
            "data": data,
            "composition": composition,
            "property": property_name,
            "material": material,
            "mode": mode,
        }

    def _apply_loaded_state(self, state, loaded):
        files = loaded["files"]
        saved_records_by_file = loaded["records_by_file"]
        data = loaded["data"]
        composition = loaded["composition"]
        property_name = loaded["property"]
        material = loaded["material"]
        mode = loaded["mode"]
        self.filelist = files
        self.records_by_file = saved_records_by_file
        self.data = data
        self.composition = composition
        self.property = property_name
        self.material = material
        temperature_range = state.get("temperature_range", ["", ""])
        if isinstance(temperature_range, list) and len(temperature_range) == 2:
            self.mintemperature_input.setText(str(temperature_range[0]))
            self.maxtemperature_input.setText(str(temperature_range[1]))
        self.step_input.setText(str(state.get("step", "")))
        self.select_combobox.setCurrentText(mode)

    def load_state(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load State", "", "JSON Files (*.json)")
        if not file_path:
            return
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            loaded = self._load_state_data(state)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            critical("Load State Error", str(e), self)
            return

        self._apply_loaded_state(state, loaded)

    def run_action(self):
        try:
            min_temp = float(self.mintemperature_input.text())
            max_temp = float(self.maxtemperature_input.text())
        except ValueError:
            critical("Input Error", "Please enter valid numeric values for temperature range.", self)
            return
        if min_temp >= max_temp:
            critical("Input Error", "Minimum temperature must be less than maximum temperature.", self)
            return
        step_text = self.step_input.text().strip()
        try:
            step = None if not step_text else float(step_text)
            if step is not None and (not np.isfinite(step) or step <= 0):
                raise ValueError
        except ValueError:
            critical("Input Error", "Step must be a positive finite number or blank.", self)
            return
        if self.select_combobox.currentText() == "raw data":
            try:
                graph_data = calculate_raw_data(self.data, min_temp, max_temp, self.config, step=step)
                graph_canvases = create_graph_canvases(graph_data, "raw data")
            except ValueError as e:
                critical("Data Processing Error", str(e), self)
                return
            self.display_graph_canvases(graph_canvases)
        elif self.select_combobox.currentText() == "composition":
            try:
                graph_data = calculate_composition_data(self.data, min_temp, max_temp, self.config, step=step)
                graph_canvases = create_graph_canvases(graph_data, "composition")
            except ValueError as e:
                critical("Data Processing Error", str(e), self)
                return
            self.display_graph_canvases(graph_canvases)
        elif self.select_combobox.currentText() == "new composition":
            if not self.property or not self.material or self.material not in self.composition.get(self.property, {}):
                critical("Input Error", "Please select and save a new composition in the phase diagram first.", self)
                return
            try:
                graph_data = calculate_new_composition_data(self.data, min_temp, max_temp, self.config, (self.property, self.material, (self.composition[self.property][self.material])), step=step)
                graph_canvases = create_graph_canvases(graph_data, "new composition")
            except (ValueError, KeyError) as e:
                critical("Data Processing Error", str(e), self)
                return
            self.display_graph_canvases(graph_canvases)

    def display_graph_canvases(self, graph_canvases):
        self.clear_graphs()

        if not graph_canvases:
            if self.empty_label is None:
                self.empty_label = QLabel("Graph will be displayed here")
                self.empty_label.setMinimumHeight(400)
                self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.graph_layout.insertWidget(self.graph_layout.count() - 1, self.empty_label,)
            return

        if self.empty_label is not None:
            self.graph_layout.removeWidget(self.empty_label)
            self.empty_label.deleteLater()
            self.empty_label = None

        for canvas in graph_canvases:
            self.graph_layout.insertWidget(self.graph_layout.count() - 1, canvas,)
            self.graph_canvas.append(canvas)

    def export_data(self):
        return

    def making_export_data(self, step = 0.01):
        return

    def clear_graphs(self):
        for canvas in self.graph_canvas:
            self.graph_layout.removeWidget(canvas)
            canvas.deleteLater()

        self.graph_canvas.clear()

    def phase_diagram(self):
        phase_diagram = PhaseDiagramWindow(self.data, self.config, self.composition)
        if phase_diagram.exec() == QDialog.DialogCode.Accepted:
            A = phase_diagram.get_composition_data()
            self.composition = A.get("composition", {})
            self.property = A.get("property", "")
            self.material = A.get("material", "")

    def on_select_changed(self, index):
        if self.select_combobox.currentText() == "new composition":
            self.phase_button.setVisible(True)
        else:
            self.phase_button.setVisible(False)
