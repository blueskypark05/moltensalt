import math
import hashlib
import json
from numbers import Real

import numpy as np

from core.data_calculation import approx_correlation, calculate_correlation, _representative_correlation
from core.quality_weights import temperature_weights


def calculate_representative_curve(records, quality_results, config, salt, property_name, composition, step=0.01, independent_experiment_pairs=None):
    """Return the quality-weighted representative curve for one composition.

    Inactive formula values and weights are NaN.  ``active_status`` is one of
    ``no_active``, ``single_active``, or ``multiple_active`` for each temperature.
    """
    if not isinstance(step, Real) or isinstance(step, bool) or not math.isfinite(step) or step <= 0:
        raise ValueError("step must be a positive finite number.")
    try:
        composition = tuple(composition)
    except TypeError as error:
        raise ValueError("composition must be a sequence.") from error

    selected = [
        record for record in records
        if record.get("salt") == salt and record.get("property") == property_name
        and tuple(record.get("composition", ())) == composition
    ]
    formula_ids = [record.get("formula_id") for record in selected]
    if not selected or None in formula_ids or len(formula_ids) != len(set(formula_ids)):
        raise ValueError("records must contain unique formula_id values for the requested composition.")
    missing = [formula_id for formula_id in formula_ids if formula_id not in quality_results]
    if missing:
        raise ValueError(f"quality_results is missing formula_id values: {', '.join(map(str, missing))}")
    for record in selected:
        quality = quality_results[record["formula_id"]]
        if (
            quality.get("salt") != record["salt"]
            or quality.get("property") != record["property"]
            or tuple(quality.get("composition", ())) != tuple(record["composition"])
        ):
            raise ValueError(f"quality_results does not match record {record['formula_id']!r}.")

    active_records = [record for record in selected if quality_results[record["formula_id"]]["W"] is not None and quality_results[record["formula_id"]]["W"] > 0]
    if not active_records:
        raise ValueError("No formulas with available quality weights for the requested composition.")

    ranges = [quality_results[record["formula_id"]]["temperature_range_K"] for record in active_records]
    lower, upper = min(value[0] for value in ranges), max(value[1] for value in ranges)
    boundaries = np.asarray([point for value in ranges for point in value], dtype=float)
    active_ranges = _merge_ranges(ranges)
    gap_points = [(left[1] + right[0]) / 2 for left, right in zip(active_ranges, active_ranges[1:])]
    grid_count = int(math.floor((upper - lower) / step + 1e-12))
    grid = lower + step * np.arange(grid_count + 1, dtype=float)
    if not np.isclose(grid[-1], upper, rtol=0, atol=max(1e-10, step * 1e-9)):
        grid = np.append(grid, upper)
    points = np.concatenate((grid, boundaries, gap_points))
    points = points[(points >= lower) & (points <= upper)]
    temperature = _unique_sorted(points, step)

    values = {}
    formula_metadata = {}
    for record in active_records:
        formula_id = record["formula_id"]
        source_temperature, source_values, _ = calculate_correlation(
            property_name, salt, composition, record["correlation"], config, step,
            type="correlation_raw",
        )
        lo, hi = quality_results[formula_id]["temperature_range_K"]
        source_valid = (source_temperature >= lo) & (source_temperature <= hi)
        source_temperature, source_values = source_temperature[source_valid], source_values[source_valid]
        aligned = np.full(temperature.shape, np.nan, dtype=float)
        valid = (temperature >= lo) & (temperature <= hi)
        interpolable = valid & (temperature >= source_temperature[0]) & (temperature <= source_temperature[-1])
        aligned[interpolable] = np.interp(temperature[interpolable], source_temperature, source_values)
        for index in np.flatnonzero(valid & ~interpolable):
            _, endpoint_value, _ = calculate_correlation(
                property_name, salt, composition, record["correlation"], config, step,
                temperature_bounds=(temperature[index], temperature[index]), type="correlation_raw",
            )
            aligned[index] = endpoint_value[0]
        values[formula_id] = aligned
        formula_metadata[formula_id] = {
            "temperature_range_K": [float(lo), float(hi)],
            "base_weight": float(quality_results[formula_id]["W"]),
            "quality_status": quality_results[formula_id]["status"],
            "experiment_id": quality_results[formula_id].get("experiment_id"),
            "source_id": quality_results[formula_id].get("source_id"),
        }

    weights = {formula_id: np.full(temperature.shape, np.nan, dtype=float) for formula_id in values}
    active_formula_ids = []
    active_status = []
    weighted_average = np.full(temperature.shape, np.nan, dtype=float)
    for index, point in enumerate(temperature):
        point_weights = temperature_weights(quality_results, salt, property_name, composition, float(point))
        active = [formula_id for formula_id in values if formula_id in point_weights]
        active_formula_ids.append(active)
        active_status.append(("no_active", "single_active", "multiple_active")[min(len(active), 2)])
        if active:
            for formula_id in active:
                weights[formula_id][index] = point_weights[formula_id]["weight"]
            weighted_average[index] = sum(values[formula_id][index] * weights[formula_id][index] for formula_id in active)

    valid = np.isfinite(weighted_average)
    if not np.any(valid):
        raise ValueError("No active temperatures for the requested composition.")
    coefficients = approx_correlation(
        property_name,
        (temperature[valid], weighted_average[valid]),
        config,
        temperature_ranges=active_ranges,
    )
    model = config["correlation_model"][property_name]
    representative = {
        "model": model["model"],
        "degree": model["degree"],
        "coefficients": [float(value) for value in coefficients],
        "correlation": _representative_correlation(coefficients, model["model"]),
        "valid_temperature_ranges_K": active_ranges,
        "fitted_extent_K": [float(temperature[valid][0]), float(temperature[valid][-1])],
    }
    if len(active_ranges) == 1:
        representative["temperature_range_K"] = active_ranges[0]
    return {
        "salt": salt,
        "property": property_name,
        "composition": composition,
        "formula_ids": list(values),
        "excluded_formula_ids": [record["formula_id"] for record in selected if record not in active_records],
        "formulas": formula_metadata,
        "temperature": temperature,
        "values": values,
        "weights": weights,
        "active_formula_ids": active_formula_ids,
        "active_status": active_status,
        "weighted_average": weighted_average,
        "representative": representative,
        "independent_experiment_pairs": None if independent_experiment_pairs is None else [tuple(pair) for pair in independent_experiment_pairs],
    }


def calculate_representative_fit_residual(curve):
    """Return the representative-refit residual candidate, not a standard uncertainty."""
    try:
        temperature = np.asarray(curve["temperature"], dtype=float)
        weighted_average = np.asarray(curve["weighted_average"], dtype=float)
        representative = curve["representative"]
        coefficients = np.asarray(representative["coefficients"], dtype=float)
        model = representative["model"]
        ranges = representative["valid_temperature_ranges_K"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("curve must contain representative-curve results.") from error
    if temperature.ndim != 1 or weighted_average.shape != temperature.shape:
        raise ValueError("temperature and weighted_average must be matching one-dimensional arrays.")
    if coefficients.ndim != 1 or not coefficients.size or not np.all(np.isfinite(coefficients)):
        raise ValueError("representative coefficients must be finite.")
    if model not in {"polynomial", "arrhenius"}:
        raise ValueError(f"Unsupported representative model: {model}")

    valid_ranges = _validate_ranges(ranges)
    in_range = np.zeros(temperature.shape, dtype=bool)
    for lower, upper in valid_ranges:
        in_range |= (temperature >= lower) & (temperature <= upper)
    valid = in_range & np.isfinite(temperature) & np.isfinite(weighted_average) & (weighted_average != 0)
    if model == "arrhenius":
        valid &= temperature > 0
        with np.errstate(over="ignore", invalid="ignore"):
            predicted = np.exp(np.polyval(coefficients, 1 / temperature))
    else:
        predicted = np.polyval(coefficients, temperature)
    valid &= np.isfinite(predicted)
    if not np.any(valid):
        raise ValueError("No valid representative points are available for residual calculation.")

    temperature = temperature[valid]
    weighted_average = weighted_average[valid]
    predicted = predicted[valid]
    relative_residual = (weighted_average - predicted) / weighted_average
    relative_rms = float(np.sqrt(np.mean(relative_residual ** 2)))
    return {
        "salt": curve.get("salt"),
        "property": curve.get("property"),
        "composition": tuple(curve.get("composition", ())),
        "formula_ids": list(curve.get("formula_ids", ())),
        "status": "candidate_only_not_standard_uncertainty",
        "status_detail": "Representative-refit residual candidate; not an approved standard uncertainty or 95% interval.",
        "temperature": temperature,
        "y_bar": weighted_average,
        "y_hat": predicted,
        "relative_residual": relative_residual,
        "r": relative_rms,
        "u_repfit": relative_rms * np.abs(predicted),
        "used_point_count": int(temperature.size),
        "valid_temperature_ranges_K": valid_ranges,
        "representative_signature": _curve_signature(curve),
    }


def calculate_total_uncertainty_candidate(curve, fit_residual, relative_uncertainties):
    """Combine source relative standard-uncertainty inputs with the fit candidate.

    The result is a candidate only, not an approved standard uncertainty or 95% interval.
    """
    _validate_curve_residual_match(curve, fit_residual)
    if not isinstance(relative_uncertainties, dict):
        raise ValueError("relative_uncertainties must be a dictionary keyed by formula_id.")

    formula_ids = list(curve["formula_ids"])
    extra = set(relative_uncertainties) - set(formula_ids)
    if extra:
        raise ValueError(f"relative_uncertainties contains unknown formula_id values: {', '.join(map(str, sorted(extra, key=str)))}")
    source_uncertainties = {
        formula_id: _relative_uncertainty_components(relative_uncertainties.get(formula_id))
        for formula_id in formula_ids
    }

    curve_temperature = np.asarray(curve["temperature"], dtype=float)
    residual_temperature = np.asarray(fit_residual["temperature"], dtype=float)
    indices = _temperature_indices(curve_temperature, residual_temperature)
    values = {formula_id: np.asarray(curve["values"][formula_id], dtype=float) for formula_id in formula_ids}
    weights = {formula_id: np.asarray(curve["weights"][formula_id], dtype=float) for formula_id in formula_ids}
    residual_values = np.asarray(fit_residual["u_repfit"], dtype=float)
    residual_y_hat = np.asarray(fit_residual["y_hat"], dtype=float)
    if residual_values.shape != residual_temperature.shape or not np.all(np.isfinite(residual_values)) or np.any(residual_values < 0):
        raise ValueError("fit_residual u_repfit must contain finite, non-negative values.")
    if residual_y_hat.shape != residual_temperature.shape or not np.all(np.isfinite(residual_y_hat)):
        raise ValueError("fit_residual y_hat must contain finite values aligned with temperature.")

    active_formula_ids, point_weights, source_components = [], [], []
    u_sources = np.full(residual_temperature.shape, np.nan, dtype=float)
    status_by_temperature = []
    missing_formula_ids = []
    for output_index, curve_index in enumerate(indices):
        active = list(curve["active_formula_ids"][curve_index])
        if not active or any(formula_id not in formula_ids for formula_id in active):
            raise ValueError("curve contains invalid active_formula_ids.")
        active_formula_ids.append(active)
        metadata = curve.get("formulas", {})
        if len(active) > 1:
            independent_pairs = curve.get("independent_experiment_pairs")
            if independent_pairs is None:
                raise ValueError("Multiple active formulas require verified independent experiments.")
            allowed = {frozenset(pair) for pair in independent_pairs}
            experiment_ids = [metadata[formula_id].get("experiment_id") for formula_id in active]
            if any(experiment_id is None for experiment_id in experiment_ids):
                raise ValueError("Multiple active formulas require explicit experiment identities.")
            for left in range(len(active)):
                for right in range(left + 1, len(active)):
                    if experiment_ids[left] == experiment_ids[right] or frozenset((experiment_ids[left], experiment_ids[right])) not in allowed:
                        raise ValueError("Multiple active formulas are not verified as independent experiments.")
        per_formula, active_weights, known_terms, missing = {}, {}, [], []
        for formula_id in active:
            weight, value = weights[formula_id][curve_index], values[formula_id][curve_index]
            if not math.isfinite(weight) or not math.isfinite(value):
                raise ValueError("curve active formulas must have finite values and weights.")
            uncertainty = source_uncertainties[formula_id]
            item = {
                "weight": float(weight), "value": float(value),
                "measurement": uncertainty["measurement"], "fitting": uncertainty["fitting"],
                "u_i_rel": uncertainty["u_i_rel"], "u_i": None, "status": uncertainty["status"],
            }
            if uncertainty["u_i_rel"] is None:
                missing.append(formula_id)
            else:
                u_i = uncertainty["u_i_rel"] * abs(value)
                contribution = weight * u_i
                item["u_i"] = float(u_i)
                item["contribution"] = float(contribution)
                known_terms.append(contribution ** 2)
            per_formula[formula_id] = item
            active_weights[formula_id] = float(weight)
        source_components.append(per_formula)
        point_weights.append(active_weights)
        missing_formula_ids.append(missing)
        if not known_terms:
            status = "unavailable"
        elif missing or any(per_formula[formula_id]["status"] == "partial_component" for formula_id in active):
            status = "partial"
            u_sources[output_index] = math.sqrt(math.fsum(known_terms))
        else:
            status = "complete"
            u_sources[output_index] = math.sqrt(math.fsum(known_terms))
        status_by_temperature.append(status)

    u_total = np.where(np.isfinite(u_sources), np.hypot(u_sources, residual_values), np.nan)
    overall_status = _candidate_status(status_by_temperature)
    return {
        "salt": curve.get("salt"),
        "property": curve.get("property"),
        "composition": tuple(curve.get("composition", ())),
        "formula_ids": formula_ids,
        "status": overall_status,
        "status_detail": "Total uncertainty candidate; not an approved standard uncertainty or 95% interval.",
        "temperature": residual_temperature,
        "y_hat": residual_y_hat,
        "active_formula_ids": active_formula_ids,
        "weights": point_weights,
        "source_components": source_components,
        "missing_formula_ids": missing_formula_ids,
        "u_sources": u_sources,
        "u_repfit": residual_values,
        "u_total_candidate": u_total,
        "status_by_temperature": status_by_temperature,
        "valid_temperature_ranges_K": _validate_ranges(curve["representative"]["valid_temperature_ranges_K"]),
    }


def calculate_total_uncertainty_interval_candidate(total_candidate, fit_residual, k=1.96):
    """Return normal-approximation intervals for a total-uncertainty candidate only."""
    if not isinstance(k, Real) or isinstance(k, bool) or not math.isfinite(k) or k <= 0:
        raise ValueError("k must be a positive finite number.")
    _validate_total_residual_match(total_candidate, fit_residual)

    temperature = np.asarray(total_candidate["temperature"], dtype=float)
    y_hat = np.asarray(fit_residual["y_hat"], dtype=float)
    u_total = np.asarray(total_candidate["u_total_candidate"], dtype=float)
    total_statuses = list(total_candidate["status_by_temperature"])
    if u_total.ndim != 1 or u_total.shape != temperature.shape:
        raise ValueError("u_total_candidate must be one-dimensional and aligned with temperature.")
    if len(total_statuses) != temperature.size or any(status not in {"complete", "partial", "unavailable"} for status in total_statuses):
        raise ValueError("status_by_temperature must be aligned total-candidate statuses.")
    if total_candidate.get("status") != _candidate_status(total_statuses):
        raise ValueError("total_candidate status does not match status_by_temperature.")
    if np.any(np.isinf(u_total)) or np.any(np.isfinite(u_total) & (u_total < 0)):
        raise ValueError("u_total_candidate must contain non-negative values or NaN.")

    lower = np.full(temperature.shape, np.nan, dtype=float)
    upper = np.full(temperature.shape, np.nan, dtype=float)
    interval_statuses = []
    for index, total_status in enumerate(total_statuses):
        if total_status == "unavailable" or not math.isfinite(u_total[index]):
            interval_statuses.append("unavailable_candidate")
            continue
        lower[index] = y_hat[index] - k * u_total[index]
        upper[index] = y_hat[index] + k * u_total[index]
        interval_statuses.append(f"{total_status}_candidate")
    return {
        "salt": total_candidate["salt"],
        "property": total_candidate["property"],
        "composition": tuple(total_candidate["composition"]),
        "formula_ids": list(total_candidate["formula_ids"]),
        "status": _interval_candidate_status(interval_statuses),
        "status_detail": "Normal-approximation interval candidate; not an approved 95% confidence or uncertainty interval.",
        "temperature": temperature,
        "y_hat": y_hat,
        "u_total_candidate": u_total,
        "lower_candidate": lower,
        "upper_candidate": upper,
        "k": float(k),
        "status_by_temperature": interval_statuses,
        "valid_temperature_ranges_K": _validate_ranges(total_candidate["valid_temperature_ranges_K"]),
    }


def _relative_uncertainty_components(value):
    if value is None:
        return {"measurement": None, "fitting": None, "u_i_rel": None, "status": "missing"}
    if not isinstance(value, dict) or set(value) - {"measurement", "fitting"}:
        raise ValueError("Each relative uncertainty must contain only measurement and/or fitting.")
    components = {key: value.get(key) for key in ("measurement", "fitting")}
    supplied = [item for item in components.values() if item is not None]
    if not supplied:
        return {**components, "u_i_rel": None, "status": "missing"}
    if any(not isinstance(item, Real) or isinstance(item, bool) or not math.isfinite(item) or item < 0 for item in supplied):
        raise ValueError("Relative standard uncertainties must be finite, non-negative values.")
    return {
        **components,
        "u_i_rel": math.sqrt(math.fsum(item ** 2 for item in supplied)),
        "status": "complete" if len(supplied) == 2 else "partial_component",
    }


def _validate_total_residual_match(total_candidate, fit_residual):
    try:
        total_temperature = np.asarray(total_candidate["temperature"], dtype=float)
        residual_temperature = np.asarray(fit_residual["temperature"], dtype=float)
        total_y_hat = np.asarray(total_candidate["y_hat"], dtype=float)
        residual_y_hat = np.asarray(fit_residual["y_hat"], dtype=float)
        total_ranges = _validate_ranges(total_candidate["valid_temperature_ranges_K"])
        residual_ranges = _validate_ranges(fit_residual["valid_temperature_ranges_K"])
        total_formula_ids = list(total_candidate["formula_ids"])
        residual_formula_ids = list(fit_residual["formula_ids"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("total_candidate and fit_residual must contain aligned candidate results.") from error
    if any(total_candidate.get(key) != fit_residual.get(key) for key in ("salt", "property", "composition")):
        raise ValueError("total_candidate and fit_residual identities do not match.")
    if total_formula_ids != residual_formula_ids:
        raise ValueError("total_candidate and fit_residual formula_ids do not match.")
    if total_ranges != residual_ranges:
        raise ValueError("total_candidate and fit_residual valid temperature ranges do not match.")
    if total_temperature.ndim != 1 or residual_temperature.ndim != 1 or total_temperature.shape != residual_temperature.shape:
        raise ValueError("total_candidate and fit_residual temperatures must be one-dimensional and aligned.")
    if not np.all(np.isfinite(total_temperature)) or not np.all(np.isfinite(residual_temperature)):
        raise ValueError("total_candidate and fit_residual temperatures must be finite.")
    if not np.allclose(total_temperature, residual_temperature, rtol=0, atol=1e-10):
        raise ValueError("total_candidate and fit_residual temperatures do not match.")
    if total_y_hat.shape != total_temperature.shape or residual_y_hat.shape != residual_temperature.shape:
        raise ValueError("total_candidate and fit_residual y_hat must be aligned with temperature.")
    if not np.all(np.isfinite(total_y_hat)) or not np.all(np.isfinite(residual_y_hat)):
        raise ValueError("total_candidate and fit_residual y_hat must be finite.")
    if not np.allclose(total_y_hat, residual_y_hat, rtol=1e-12, atol=1e-12):
        raise ValueError("total_candidate and fit_residual y_hat do not match.")


def _validate_curve_residual_match(curve, fit_residual):
    try:
        curve_formula_ids = list(curve["formula_ids"])
        residual_formula_ids = list(fit_residual["formula_ids"])
        curve_ranges = _validate_ranges(curve["representative"]["valid_temperature_ranges_K"])
        residual_ranges = _validate_ranges(fit_residual["valid_temperature_ranges_K"])
        curve_temperature = np.asarray(curve["temperature"], dtype=float)
        residual_temperature = np.asarray(fit_residual["temperature"], dtype=float)
        active = curve["active_formula_ids"]
        values, weights = curve["values"], curve["weights"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("curve and fit_residual must be representative-curve results.") from error
    try:
        unique_formula_ids = set(curve_formula_ids)
    except TypeError as error:
        raise ValueError("curve formula_ids must be hashable.") from error
    if not curve_formula_ids or len(curve_formula_ids) != len(unique_formula_ids):
        raise ValueError("curve formula_ids must be unique and non-empty.")
    if curve_formula_ids != residual_formula_ids:
        raise ValueError("curve and fit_residual formula_ids do not match.")
    if curve_ranges != residual_ranges:
        raise ValueError("curve and fit_residual valid temperature ranges do not match.")
    if fit_residual.get("representative_signature") != _curve_signature(curve):
        raise ValueError("curve and fit_residual representative contents do not match.")
    if any(curve.get(key) != fit_residual.get(key) for key in ("salt", "property", "composition")):
        raise ValueError("curve and fit_residual identities do not match.")
    if curve_temperature.ndim != 1 or residual_temperature.ndim != 1:
        raise ValueError("curve and fit_residual temperatures must be one-dimensional and aligned.")
    if not np.all(np.isfinite(curve_temperature)) or not np.all(np.isfinite(residual_temperature)):
        raise ValueError("curve and fit_residual temperatures must be finite.")
    if not isinstance(values, dict) or not isinstance(weights, dict):
        raise ValueError("curve values and weights must be dictionaries keyed by formula_id.")
    for formula_id in curve_formula_ids:
        try:
            value = np.asarray(values[formula_id], dtype=float)
            weight = np.asarray(weights[formula_id], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"curve values and weights are missing or invalid for {formula_id!r}.") from error
        if value.ndim != 1 or weight.ndim != 1 or value.shape != curve_temperature.shape or weight.shape != curve_temperature.shape:
            raise ValueError(f"curve values and weights must be one-dimensional and match temperature for {formula_id!r}.")
    if not isinstance(active, list) or len(active) != curve_temperature.size:
        raise ValueError("curve active_formula_ids must be a list aligned with temperature.")
    for formula_ids in active:
        if not isinstance(formula_ids, list):
            raise ValueError("curve active_formula_ids must contain only known formula_id values.")
        try:
            valid_ids = all(formula_id in unique_formula_ids for formula_id in formula_ids)
            no_duplicates = len(formula_ids) == len(set(formula_ids))
        except TypeError as error:
            raise ValueError("curve active_formula_ids must contain hashable formula_id values.") from error
        if not valid_ids:
            raise ValueError("curve active_formula_ids must contain only known formula_id values.")
        if not no_duplicates:
            raise ValueError("curve active_formula_ids must not contain duplicate formula_id values.")
    _temperature_indices(curve_temperature, residual_temperature)


def _temperature_indices(curve_temperature, residual_temperature):
    if len(np.unique(curve_temperature)) != curve_temperature.size or len(np.unique(residual_temperature)) != residual_temperature.size:
        raise ValueError("curve and fit_residual temperatures must not contain duplicates.")
    indices = []
    for point in residual_temperature:
        index = int(np.searchsorted(curve_temperature, point))
        candidates = [candidate for candidate in (index - 1, index) if 0 <= candidate < curve_temperature.size]
        matches = [candidate for candidate in candidates if np.isclose(curve_temperature[candidate], point, rtol=0, atol=1e-10)]
        if len(matches) != 1:
            raise ValueError("curve and fit_residual temperatures do not match.")
        indices.append(matches[0])
    return indices


def _unique_sorted(values, step):
    values = np.sort(np.asarray(values, dtype=float))
    if not values.size:
        return values
    tolerance = max(1e-10, step * 1e-9)
    result = [values[0]]
    for value in values[1:]:
        if value - result[-1] > tolerance:
            result.append(value)
    return np.asarray(result, dtype=float)


def _curve_signature(curve):
    representative = curve["representative"]
    payload = {
        "model": representative.get("model"),
        "degree": representative.get("degree"),
        "coefficients": [float(value) for value in representative.get("coefficients", ())],
        "ranges": _validate_ranges(representative.get("valid_temperature_ranges_K")),
        "temperature": np.asarray(curve.get("temperature"), dtype=float).tolist(),
        "weighted_average": [
            float(value) if np.isfinite(value) else None
            for value in np.asarray(curve.get("weighted_average"), dtype=float)
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _candidate_status(statuses):
    if statuses and all(status == "complete" for status in statuses):
        return "complete"
    if statuses and all(status == "unavailable" for status in statuses):
        return "unavailable"
    return "partial"


def _interval_candidate_status(statuses):
    if statuses and all(status == "complete_candidate" for status in statuses):
        return "complete_candidate"
    if statuses and all(status == "unavailable_candidate" for status in statuses):
        return "unavailable_candidate"
    return "partial_candidate"


def _validate_ranges(ranges):
    try:
        ranges = [[float(lower), float(upper)] for lower, upper in ranges]
    except (TypeError, ValueError) as error:
        raise ValueError("valid_temperature_ranges_K must contain [lower, upper] ranges.") from error
    if not ranges or any(not np.all(np.isfinite(value)) or value[0] > value[1] for value in ranges):
        raise ValueError("valid_temperature_ranges_K must contain finite ordered ranges.")
    return ranges


def _merge_ranges(ranges):
    merged = []
    for lower, upper in sorted(ranges):
        if merged and lower <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], upper)
        else:
            merged.append([float(lower), float(upper)])
    return merged
