import math

from PyQt6.QtWidgets import QComboBox, QDialog, QLabel, QVBoxLayout, QHBoxLayout, QLineEdit

class PhaseDiagramWindow(QDialog):
    def __init__(self, data, config, composition):
        super().__init__()
        self.setWindowTitle("Phase Diagram")
        self.resize(600, 400)
        self.data = data
        self.config = config
        self.composition = composition
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        layout.addLayout(self.select_materials())
        self.composition_layout = QHBoxLayout()
        layout.addLayout(self.composition_layout)
        self.on_material_changed()
        layout.addStretch()

        self.setLayout(layout)

    def get_composition_data(self):
        return self.composition

    def select_materials(self):
        layout = QHBoxLayout()
        self.select_property = QComboBox(self)
        for property_name, materials in self.data.items():
            if any(
                thermal_dic["selected"]
                for compositions in materials.values()
                for correlations in compositions.values()
                for thermal_dic in correlations
            ):
                self.select_property.addItem(property_name)
        layout.addWidget(QLabel("Property:"))
        layout.addWidget(self.select_property)

        self.select_material = QComboBox(self)
        if self.select_property.currentText() != '':
            for item in self.data[self.select_property.currentText()].keys():
                if any(
                    thermal_dic["selected"]
                    for correlations in self.data[self.select_property.currentText()][item].values()
                    for thermal_dic in correlations
                ):
                    self.select_material.addItem(item)
        layout.addWidget(QLabel("Material:"))
        layout.addWidget(self.select_material)

        self.select_property.currentIndexChanged.connect(self.update_composition_options)
        self.select_material.currentIndexChanged.connect(self.on_material_changed)

        layout.addStretch()

        return layout

    def update_composition_options(self):
        was_blocked = self.select_material.blockSignals(True)
        try:
            self.select_material.clear()
            selected_property = self.select_property.currentText()
            for item in self.data[selected_property].keys():
                if any(
                    thermal_dic["selected"]
                    for correlations in self.data[selected_property][item].values()
                    for thermal_dic in correlations
                ):
                    self.select_material.addItem(item)
        finally:
            self.select_material.blockSignals(was_blocked)

        self.on_material_changed()

    def on_material_changed(self):
        while self.composition_layout.count():
            item = self.composition_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.composition_layout.addWidget(QLabel("Composition(mole fraction):"))
        try:
            self.composition_inputs = []
            self.composition_number = []
            for index, item in enumerate(self.config["materials"][self.select_material.currentText()]):
                self.composition_layout.addWidget(QLabel(f"{item}: "))
                line_edit = QLineEdit()
                line_edit.textEdited.connect(lambda text, i=index: self.on_composition_changed(i))
                self.composition_layout.addWidget(line_edit)
                self.composition_number.append(line_edit)
                self.composition_inputs.append(False)
        except KeyError:
            pass
        self.composition_layout.addStretch()

    def on_composition_changed(self, item):
        try:
            value = float(self.composition_number[item].text())
        except ValueError:
            self.composition_inputs[item] = False
            self.composition_number[item].setText("")
            return

        if not math.isfinite(value) or not 0 <= value <= 1:
            self.composition_inputs[item] = False
            self.composition_number[item].setText("")
            return

        self.composition_inputs[item] = True
        if self.composition_inputs.count(False) == 1:
            for i in range(len(self.composition_inputs)):
                if not self.composition_inputs[i]:
                    remaining = 1 - sum(
                        float(self.composition_number[j].text())
                        for j in range(len(self.composition_inputs))
                        if j != i
                    )
                    if 0 <= remaining <= 1:
                        self.composition_number[i].setText(str(remaining))
                        self.composition_inputs = [False] * len(self.composition_inputs)
