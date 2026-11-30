import copy
import re
from numbers import Real
import numpy as np

_RANGE_RE = re.compile(r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*-\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(C|°C|K)\s*$")

def _temperature_range(value):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        start, end, unit = value
    elif isinstance(value, str):
        match = _RANGE_RE.match(value)
        if not match:
            raise ValueError("invalid temperature_range")
        start, end, unit = match.groups()
    else:
        raise ValueError("invalid temperature_range")
    start, end = float(start), float(end)
    unit = "C" if str(unit).strip() == "°C" else str(unit).strip()
    if unit not in {"C", "K"} or not np.isfinite([start, end]).all() or start >= end:
        raise ValueError("invalid temperature_range")
    if unit == "K" and start <= 0:
        raise ValueError("kelvin temperature_range must be positive")
    return start, end, unit

def _quality_status(quality):
    status = "unavailable" if quality is None else "valid"
    if quality is not None and not isinstance(quality, dict):
        status = "invalid"
    if isinstance(quality, dict):
        n = quality.get("n_points")
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n <= 0):
            status = "invalid"
        for key in ("u_measurement", "u_fit", "u_total"):
            uncertainty = quality.get(key)
            if (uncertainty is not None and
                    (not isinstance(uncertainty, dict) or
                     not isinstance(uncertainty.get("value"), Real) or
                     isinstance(uncertainty.get("value"), bool) or
                     not np.isfinite(float(uncertainty["value"])) or
                     float(uncertainty["value"]) < 0 or
                     uncertainty.get("type") not in {"relative", "absolute_SI"})):
                status = "invalid"
    return status


def _normalized_thermal(thermal):
    start, end, range_unit = _temperature_range(thermal.get("temperature_range"))
    formula_unit = thermal.get("temperature_unit") or range_unit
    formula_unit = "C" if str(formula_unit).strip() == "°C" else str(formula_unit).strip()
    if formula_unit not in {"C", "K"}:
        raise ValueError("invalid temperature_unit")
    formula = thermal.get("value")
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("formula/value is missing")
    if formula_unit == "C":
        formula = re.sub(r"\bT\b", "(T-273.15)", formula)
    if range_unit == "C":
        start, end = start + 273.15, end + 273.15
    normalized = copy.deepcopy(thermal)
    normalized.update({"value": formula, "temperature_range": f"{start:.17g}-{end:.17g} K",
                       "temperature_unit": "K", "_raw_temperature_range": copy.deepcopy(thermal.get("temperature_range")),
                       "_raw_temperature_unit": thermal.get("temperature_unit")})
    quality = copy.deepcopy(thermal.get("quality"))
    status = _quality_status(quality)
    normalized["quality"], normalized["quality_status"] = quality, status
    return normalized

def _record_metadata(path, raw, experiment, composition, thermal, quality, experiment_index, composition_index, thermal_index):
    document_id = raw.get("source_id", raw.get("source", path.name))
    source_id = f"{path.name}::{document_id}"
    local_experiment_id = experiment.get("id", experiment.get("experiment_id", ""))
    local_composition_id = composition.get("id", composition.get("composition_id", ""))
    local_formula_id = thermal.get("formula_id", thermal.get("id", ""))
    return {
        "source_id": source_id,
        "source_document_id": document_id,
        "experiment_id": f"{source_id}::experiment::{experiment_index}::{local_experiment_id}",
        "composition_id": f"{source_id}::composition::{experiment_index}-{composition_index}::{local_composition_id}",
        "formula_id": f"{source_id}::formula::{experiment_index}-{composition_index}-{thermal_index}::{local_formula_id}",
        "local_experiment_id": local_experiment_id,
        "local_composition_id": local_composition_id,
        "local_formula_id": local_formula_id,
        "n_points": quality.get("n_points") if isinstance(quality, dict) else None,
        "raw_quality": copy.deepcopy(quality),
        "quality_status": thermal.get("quality_status", "unavailable"),
        "raw_temperature_range": copy.deepcopy(thermal.get("_raw_temperature_range")),
        "raw_temperature_unit": thermal.get("_raw_temperature_unit"),
        "thermal_comment": thermal.get("comment"),
        "composition_comment": composition.get("comment"),
    }
