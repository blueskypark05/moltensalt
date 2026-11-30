import math
from copy import deepcopy
from PyQt6.QtWidgets import QComboBox, QDialog, QLabel, QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from core.phase_geometry import composition_to_xy, convex_hull, is_inside_hull, normalize_composition

class PhaseDiagramWindow(QDialog):
    def __init__(self, data, config, composition):
        super().__init__()
        self.setWindowTitle("Phase Diagram")
        self.resize(600, 400)
        self.data = data
        self.config = config
        self.composition = deepcopy(composition)
        self.composition_number = []
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        layout.addLayout(self.select_materials())
        self.composition_layout = QHBoxLayout()
        layout.addLayout(self.composition_layout)
        self.on_material_changed()
        layout.addWidget(self.create_phase_diagram_graph())
        layout.addStretch()

        self.setLayout(layout)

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
        
        btn1 = QPushButton("Close", self)
        btn1.clicked.connect(self.close)
        layout.addWidget(btn1)
        
        btn2 = QPushButton("Save", self)
        btn2.clicked.connect(self.save_composition)
        layout.addWidget(btn2)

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
            material_name = self.select_material.currentText()
            property_name = self.select_property.currentText()
            saved_composition = self.composition.get(property_name, {}).get(material_name)
            for index, item in enumerate(self.config["materials"][material_name]):
                initial_value = "" if saved_composition is None else format(saved_composition[index], ".12g")
                self.composition_layout.addWidget(QLabel(f"{item}: "))
                line_edit = QLineEdit(initial_value)
                if index == len(self.config["materials"][material_name]) - 1:
                    line_edit.setReadOnly(True)
                else:
                    line_edit.editingFinished.connect(lambda i=index: self.on_composition_changed(i))
                self.composition_layout.addWidget(line_edit)
                self.composition_number.append(line_edit)
                self.composition_inputs.append(False)
        except KeyError:
            pass
        self.composition_layout.addStretch()

        if hasattr(self, "phase_canvas"):
            self.update_phase_diagram_graph()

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
        last = len(self.composition_number) - 1
        try:
            remaining = 1 - sum(float(self.composition_number[j].text()) for j in range(last))
            if 0 <= remaining <= 1:
                self.composition_number[last].setText(format(remaining, ".12g"))
                self.composition_inputs[last] = True
        except ValueError:
            pass
        self.update_phase_diagram_graph()

    def create_phase_diagram_graph(self):
        self.phase_figure = Figure(figsize=(5, 4), dpi=100)
        self.phase_figure.subplots_adjust(right=0.72)
        self.phase_canvas = FigureCanvas(self.phase_figure)
        self.phase_axes = self.phase_figure.add_subplot(111)
        self.update_phase_diagram_graph()
        return self.phase_canvas

    def update_phase_diagram_graph(self):
        ax = self.phase_axes
        ax.clear()

        property_name = self.select_property.currentText()
        material_name = self.select_material.currentText()
        if not property_name or not material_name:
            self.phase_canvas.draw_idle()
            return

        material_data = self.data[property_name][material_name]
        compositions = [
            normalize_composition(composition)
            for composition, correlations in material_data.items()
            if any(correlation["selected"] for correlation in correlations)
        ]
        component_names = self.config["materials"][material_name]
        component_count = len(component_names)

        user_composition = self.get_user_composition(component_count)

        if component_count == 2:
            ax.plot([0, 1], [0, 0], color="black")
            points = [(composition[0], 0) for composition in compositions]
            ax.scatter(
                [point[0] for point in points],
                [point[1] for point in points],
                color="steelblue",
                label="Selected data",
            )
            hull = convex_hull(points)
            if len(hull) >= 2:
                ax.plot(*zip(*hull), color="seagreen", linewidth=2.5, zorder=3)
            if user_composition is not None:
                user_point = (user_composition[0], 0)
                inside_hull = is_inside_hull(user_point, hull)
                ax.scatter(
                    *user_point, color="forestgreen" if inside_hull else "crimson",
                    marker="x", s=80,
                    label="Interpolable composition" if inside_hull else "Extrapolated composition",
                )
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.1, 0.1)
            ax.set_yticks([])
            ax.set_xlabel(f"{component_names[0]} mole fraction")

        elif component_count == 3:
            height = math.sqrt(3) / 2
            triangle = [(0, 0), (1, 0), (0.5, height), (0, 0)]
            ax.plot(*zip(*triangle), color="black")
            ax.text(-0.03, -0.04, component_names[0], ha="right", va="top")
            ax.text(1.03, -0.04, component_names[1], ha="left", va="top")
            ax.text(0.5, height + 0.04, component_names[2], ha="center", va="bottom")

            points = [composition_to_xy(composition) for composition in compositions]
            if points:
                ax.scatter(*zip(*points), color="steelblue", label="Selected data", zorder=4)

            hull = convex_hull(points)
            if len(hull) >= 2:
                closed_hull = hull + [hull[0]]
                if len(hull) >= 3:
                    ax.fill(*zip(*closed_hull), color="seagreen", alpha=0.12, zorder=1)
                ax.plot(*zip(*closed_hull), color="seagreen", linewidth=2.5, zorder=3)

            if user_composition is not None:
                user_point = composition_to_xy(user_composition)
                inside_hull = is_inside_hull(user_point, hull)
                ax.scatter(
                    *user_point, color="forestgreen" if inside_hull else "crimson",
                    marker="x", s=80,
                    label="Interpolable composition" if inside_hull else "Extrapolated composition",
                )
            ax.set_xlim(-0.1, 1.1)
            ax.set_ylim(-0.1, height + 0.1)
            ax.set_aspect("equal")
            ax.axis("off")

        else:
            ax.text(
                0.5, 0.5, "Phase diagrams are available for 2 or 3 components.",
                ha="center", va="center", transform=ax.transAxes,
            )
            ax.axis("off")

        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
        self.phase_canvas.draw_idle()

    def get_user_composition(self, component_count):
        if len(self.composition_number) != component_count:
            return None
        try:
            composition = tuple(float(line_edit.text()) for line_edit in self.composition_number)
        except ValueError:
            return None
        if (
            not all(math.isfinite(value) and 0 <= value <= 1 for value in composition)
            or not math.isclose(sum(composition), 1, abs_tol=1e-9)
        ):
            return None
        property_name = self.select_property.currentText()
        material_name = self.select_material.currentText()
        return composition

    def save_composition(self):
        composition = self.get_user_composition(len(self.composition_number))
        if composition is None:
            from app.dialogs import critical
            critical("Input Error", "Enter a valid composition whose fractions sum to 1.", self)
            return
        property_name = self.select_property.currentText()
        material_name = self.select_material.currentText()
        self.composition.setdefault(property_name, {})[material_name] = tuple(composition)
        self.accept()

    def get_composition_data(self):
        return {"composition": self.composition, "property": self.select_property.currentText(), "material": self.select_material.currentText()}
