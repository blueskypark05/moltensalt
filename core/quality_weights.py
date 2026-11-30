import math
from collections import defaultdict
from numbers import Real

import numpy as np

from core.unit_conversion import temperature_converter


CRITERIA = ("error", "N", "consistency")


def calculate_quality_weights(records, consistency, config, errors=None, sample_counts=None):
    records = [_validate_record(record, config) for record in records]
    errors = {} if errors is None else errors
    sample_counts = {} if sample_counts is None else sample_counts
    _validate_mapping(errors, "errors")
    _validate_mapping(sample_counts, "sample_counts")
    _validate_mapping(consistency, "consistency")
    formula_ids = [record["formula_id"] for record in records]
    if len(formula_ids) != len(set(formula_ids)):
        raise ValueError("formula_id values must be unique.")
    _validate_formula_ids(errors, formula_ids, "errors")
    _validate_formula_ids(sample_counts, formula_ids, "sample_counts")
    _validate_formula_ids(consistency, formula_ids, "consistency")

    weights = _criterion_weights(config)
    result = {}
    quality_groups = defaultdict(list)
    weight_groups = defaultdict(list)
    for record in records:
        formula_id = record["formula_id"]
        error = _error(errors.get(formula_id))
        count = _sample_count(sample_counts.get(formula_id))
        consistency_value = _consistency(consistency.get(formula_id))
        result[formula_id] = {
            "salt": record["salt"],
            "property": record["property"],
            "composition": record["composition"],
            "temperature_range_K": _temperature_range(record["correlation"], config),
            "raw": {"error": error, "N": count, "consistency": consistency_value[0]},
            "scores": {"error": None, "N": None, "consistency": consistency_value[1]},
            "criterion_weights": {},
            "missing_criteria": [],
            "status": None,
            "Q": None,
            "W": None,
            "experiment_id": record.get("experiment_id"),
            "source_id": record.get("source_id"),
        }
        quality_groups[(record["salt"], record["property"])].append(formula_id)
        weight_groups[(record["salt"], record["property"], record["composition"])].append(formula_id)

    for formula_ids in quality_groups.values():
        _normalize_scores(result, formula_ids, "error", lower_is_better=True)
        _normalize_n_scores(result, formula_ids)
        for formula_id in formula_ids:
            item = result[formula_id]
            available = [key for key in CRITERIA if item["scores"][key] is not None]
            item["missing_criteria"] = [key for key in CRITERIA if key not in available]
            if not available:
                item["status"] = "unavailable"
                continue
            total = sum(weights[key] for key in available)
            item["criterion_weights"] = {key: weights[key] / total for key in available}
            item["Q"] = sum(item["scores"][key] * item["criterion_weights"][key] for key in available)
            item["status"] = "complete" if len(available) == len(CRITERIA) else "partial"
    for formula_ids in weight_groups.values():
        total_q = sum(result[formula_id]["Q"] for formula_id in formula_ids if result[formula_id]["Q"] is not None)
        if total_q > 0:
            for formula_id in formula_ids:
                item = result[formula_id]
                if item["Q"] is not None:
                    item["W"] = item["Q"] / total_q

    return result


def temperature_weights(quality_results, salt, property_name, composition, temperature):
    if not isinstance(temperature, Real) or isinstance(temperature, bool) or not math.isfinite(temperature):
        raise ValueError("temperature must be a finite real number.")
    composition = tuple(composition)
    active = {
        formula_id: item for formula_id, item in quality_results.items()
        if item["salt"] == salt and item["property"] == property_name and item["composition"] == composition
        and item["W"] is not None and item["W"] > 0 and item["temperature_range_K"][0] <= temperature <= item["temperature_range_K"][1]
    }
    total = sum(item["W"] for item in active.values())
    return {
        formula_id: {"weight": item["W"] / total, "status": item["status"]}
        for formula_id, item in active.items()
    } if total > 0 else {}


def _criterion_weights(config):
    values = config.get("quality_criteria_weights", {key: 1 / 3 for key in CRITERIA})
    if set(values) != set(CRITERIA):
        raise ValueError("quality_criteria_weights must contain error, N, and consistency.")
    if any(not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError("quality_criteria_weights must contain positive finite values.")
    total = sum(values.values())
    return {key: values[key] / total for key in CRITERIA}


def _normalize_scores(result, formula_ids, criterion, lower_is_better):
    available = [result[formula_id]["raw"][criterion] for formula_id in formula_ids if result[formula_id]["raw"][criterion] is not None]
    if not available:
        return
    low, high = min(available), max(available)
    for formula_id in formula_ids:
        raw = result[formula_id]["raw"][criterion]
        if raw is None:
            continue
        result[formula_id]["scores"][criterion] = 0.5 if low == high else (
            (high - raw) / (high - low) if lower_is_better else (raw - low) / (high - low)
        )


def _normalize_n_scores(result, formula_ids):
    available = [result[formula_id]["raw"]["N"] for formula_id in formula_ids if result[formula_id]["raw"]["N"] is not None]
    if not available:
        return
    maximum = max(available)
    denominator = math.log1p(maximum)
    for formula_id in formula_ids:
        value = result[formula_id]["raw"]["N"]
        if value is not None:
            result[formula_id]["scores"]["N"] = math.log1p(value) / denominator if denominator else 0.0


def _error(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {"measurement", "fitting"}:
        raise ValueError("Each error input must contain only measurement and/or fitting.")
    values = [value[key] for key in ("measurement", "fitting") if key in value and value[key] is not None]
    if not values:
        return None
    if any(not isinstance(item, Real) or isinstance(item, bool) or not math.isfinite(item) or item < 0 for item in values):
        raise ValueError("Error inputs must be finite, non-negative relative errors.")
    return math.sqrt(sum(item ** 2 for item in values))


def _sample_count(value):
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("Sample counts must be positive integers.")
    return value


def _consistency(value):
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise ValueError("Consistency values must be dictionaries returned by calculate_consistency.")
    raw, score = value.get("consistency_raw"), value.get("consistency_score")
    if raw is None or score is None:
        return raw, None
    if not all(isinstance(item, Real) and not isinstance(item, bool) and math.isfinite(item) for item in (raw, score)):
        raise ValueError("Consistency values must be finite numbers.")
    return float(raw), float(score)


def _validate_record(record, config):
    required = {"formula_id", "salt", "property", "composition", "correlation"}
    if not isinstance(record, dict) or required - record.keys():
        raise ValueError("Each record must include formula_id, salt, property, composition, and correlation.")
    try:
        composition = tuple(record["composition"])
    except TypeError as error:
        raise ValueError("composition must be a sequence.") from error
    materials = config["materials"].get(record["salt"])
    if materials is None:
        raise ValueError(f"Unknown salt: {record['salt']!r}")
    if len(composition) != len(materials):
        raise ValueError("Composition length does not match the salt definition.")
    if any(not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0 for value in composition):
        raise ValueError("composition must contain finite, non-negative real values.")
    if not math.isclose(math.fsum(composition), 1, abs_tol=1e-9):
        raise ValueError("composition must sum to 1.")
    return {**record, "composition": composition}


def _validate_mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a dictionary keyed by formula_id.")


def _validate_formula_ids(value, formula_ids, name):
    extra = set(value) - set(formula_ids)
    if extra:
        raise ValueError(f"{name} contains unknown formula_id values: {', '.join(map(str, sorted(extra, key=str)))}")


def _temperature_range(correlation, config):
    try:
        bounds, unit = correlation["temperature_range"].split()
        lower, upper = (float(item) for item in bounds.split("-"))
        lower, upper = temperature_converter(lower, unit, config), temperature_converter(upper, unit, config)
    except Exception as error:
        raise ValueError("Invalid correlation temperature range.") from error
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("Invalid correlation temperature range.")
    return float(lower), float(upper)
