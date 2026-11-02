from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QDialog, QVBoxLayout

class PhaseDiagramWindow(QDialog):
    def __init__(self, data, config, composition):
        super().__init__()
        self.setWindowTitle("Phase Diagram")
        self.setGeometry(100, 100, 1200, 400)
        self.data = data
        self.config = config
        self.composition = composition
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        layout.addWidget(self.select_composition)

        self.setLayout(layout)

    def get_composition_data(self):
        return self.composition

    def select_composition(self):
        self.select_combobox = QComboBox(self)
        for item in self.data.keys():
            print(self.data.keys())
        return self.select_combobox