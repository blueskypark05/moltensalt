from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QFileDialog, QMenu, QScrollArea
from app.dialogs import critical
from pathlib import Path

class GraphCanvas(FigureCanvas):
    def wheelEvent(self, event):
        scroll_area = self.parentWidget()
        while scroll_area is not None:
            if isinstance(scroll_area, QScrollArea):
                break
            scroll_area = scroll_area.parentWidget()

        if scroll_area is None:
            super().wheelEvent(event)
            return

        scroll_bar = scroll_area.verticalScrollBar()
        scroll_amount = event.pixelDelta().y()

        if scroll_amount == 0:
            wheel_steps = event.angleDelta().y() / 120
            scroll_amount = int(wheel_steps * scroll_bar.singleStep() * 3)
        scroll_bar.setValue(scroll_bar.value() - scroll_amount)
        event.accept()

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        save_action = menu.addAction("Save Graph as ...")

        selected_action = menu.exec(event.globalPos())

        if selected_action == save_action:
            self.save_graph()

    def save_graph(self):
        file_path, selected_filter = QFileDialog.getSaveFileName(self, "Save Graph", "graph.png", "PNG Files (*.png);;JPEG Files (*.jpg *.jpeg)")

        if not file_path:
            return

        save_path = Path(file_path)
        if save_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            suffix = ".png" if selected_filter == "PNG Files (*.png)" else ".jpg"
            save_path = save_path.with_suffix(suffix)
        try:
            self.figure.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            critical("Error", f"Failed to save graph: {e}")


def create_graph_canvases(data, graph_type):
    export_data = []
    for graph_data in data:
        fig = Figure(figsize=(5, 4), dpi=100)
        canvas = GraphCanvas(fig)
        canvas.setMinimumHeight(400)
        ax = fig.add_subplot(111)
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel(rf"{graph_data[-1][0]}")
        ax.set_title(rf"{graph_data[-1][1]}")
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        ax.set_xlim(graph_data[-1][2][0], graph_data[-1][2][1])
        metadata = graph_data[-1][-1] if isinstance(graph_data[-1][-1], dict) else {}
        support = metadata.get("source_support_by_composition", [metadata])
        tooltip = []
        for entry in support:
            if "calculation_temperature_range_K" not in entry:
                continue
            if "composition" in entry:
                tooltip.append(f"Composition: {entry['composition']}")
            lo, hi = entry["calculation_temperature_range_K"]
            tooltip.append(f"Representative calculation range: {lo:g}–{hi:g} K")
            ranges = "; ".join(f"{lo:g}–{hi:g} K" for lo, hi in entry["source_temperature_ranges_K"])
            tooltip.append(f"Source-supported ranges: {ranges}")
        if tooltip:
            canvas.setToolTip("\n".join(tooltip))
        if graph_type == 'composition' and len(graph_data) > 2:
            source_count = len(graph_data) - 4
            for i in range(source_count):
                ax.plot(graph_data[i][0], graph_data[i][1], linestyle='--', label=rf"original {graph_data[i][2]}")
            average_index = source_count
            fit_index = source_count + 1
            interval_index = source_count + 2
            ax.plot(graph_data[average_index][0], graph_data[average_index][1], label="weighted average")
            ax.plot(graph_data[fit_index][0], graph_data[fit_index][1], label="fitted correlation")
            ax.fill_between(graph_data[interval_index][0], graph_data[interval_index][1], graph_data[interval_index][2], alpha=0.2)

        elif graph_type == 'new composition':
            for i in range(len(graph_data)-2):
                ax.plot(graph_data[i][0], graph_data[i][1],linestyle='--', label=rf"original {graph_data[i][2]}")
            ax.plot(graph_data[-2][0], graph_data[-2][1], color='black', label=rf"new {graph_data[-2][2]}")
        
        else:
            for i in range(len(graph_data)-1):
                ax.plot(graph_data[i][0], graph_data[i][1], label=rf"{graph_data[i][2]}")

        ax.legend()
        export_data.append(canvas)
    return export_data
