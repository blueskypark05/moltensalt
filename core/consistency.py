from collections import defaultdict
from itertools import combinations
import math
from numbers import Real

import numexpr as ne
import numpy as np

from core.unit_conversion import convert_units, temperature_converter


def calculate_consistency(records, independent_experiment_pairs, config, sample_count=101):
    records = [_validate_record(record, config) for record in records]
    if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 2:
        raise ValueError("sample_count must be an integer of at least 2.")

    formula_ids = [record["formula_id"] for record in records]
    if len(set(formula_ids)) != len(formula_ids):
        raise ValueError("formula_id values must be unique.")
    independent_pairs = _independent_experiment_pairs(independent_experiment_pairs)
    raw_values = {formula_id: [] for formula_id in formula_ids}

    groups = defaultdict(list)
    for record in records:
        groups[(record["salt"], record["property"], record["composition"])].append(record)

    for group_records in groups.values():
        for first, second in combinations(group_records, 2):
            if first["experiment_id"] == second["experiment_id"]:
                continue
            if frozenset((first["experiment_id"], second["experiment_id"])) not in independent_pairs:
                continue
            raw = _pair_raw(first, second, config, sample_count)
            if raw is not None:
                raw_values[first["formula_id"]].append((second["experiment_id"], raw[0], raw[1]))
                raw_values[second["formula_id"]].append((first["experiment_id"], raw[0], raw[1]))

    result = {
        formula_id: {"consistency_raw": _experiment_average(values), "consistency_score": None}
        for formula_id, values in raw_values.items()
    }
    score_groups = defaultdict(list)
    for record in records:
        formula_id = record["formula_id"]
        raw = result[formula_id]["consistency_raw"]
        if raw is not None:
            score_groups[(record["salt"], record["property"])].append((formula_id, raw))

    for values in score_groups.values():
        minimum = min(raw for _, raw in values)
        maximum = max(raw for _, raw in values)
        for formula_id, raw in values:
            result[formula_id]["consistency_score"] = (
                0.5 if maximum == minimum else (maximum - raw) / (maximum - minimum)
            )
    return result


def _validate_record(record, config):
    required = {"formula_id", "source_id", "experiment_id", "salt", "property", "composition", "correlation"}
    if not isinstance(record, dict) or required - record.keys():
        missing = sorted(required - set(record) if isinstance(record, dict) else required)
        raise ValueError(f"A record is missing required fields: {', '.join(missing)}")
    try:
        composition = tuple(record["composition"])
    except TypeError as error:
        raise ValueError("composition must be a sequence.") from error
    materials = config["materials"].get(record["salt"])
    if materials is None:
        raise ValueError(f"Unknown salt: {record['salt']!r}")
    if len(composition) != len(materials):
        raise ValueError("Composition length does not match the salt definition.")
    if any(
        isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0
        for value in composition
    ):
        raise ValueError("composition must contain finite, non-negative real values.")
    if not math.isclose(math.fsum(composition), 1, abs_tol=1e-9):
        raise ValueError("composition must sum to 1.")
    return {**record, "composition": composition}


def _independent_experiment_pairs(pairs):
    result = set()
    for pair in pairs:
        try:
            first, second = pair
        except (TypeError, ValueError) as error:
            raise ValueError("Each independent experiment pair must contain two experiment identifiers.") from error
        if first == second:
            raise ValueError("An independent experiment pair must contain two different experiment identifiers.")
        result.add(frozenset((first, second)))
    return result


def _pair_raw(first, second, config, sample_count):
    first_range = _temperature_range(first["correlation"], config)
    second_range = _temperature_range(second["correlation"], config)
    lower = max(first_range[0], second_range[0])
    upper = min(first_range[1], second_range[1])
    if lower >= upper:
        return None
    temperature = np.linspace(lower, upper, sample_count)
    first_values = _evaluate(first, temperature, config)
    second_values = _evaluate(second, temperature, config)
    denominator = (np.abs(first_values) + np.abs(second_values)) / 2
    difference = np.zeros_like(denominator, dtype=float)
    np.divide(np.abs(first_values - second_values), denominator, out=difference, where=denominator != 0)
    if not np.all(np.isfinite(difference)):
        raise ValueError("Correlation comparison produced a non-finite relative deviation.")
    integral = np.sum((difference[1:] + difference[:-1]) * np.diff(temperature) / 2)
    return float(integral / (upper - lower)), upper - lower


def _temperature_range(correlation, config):
    try:
        bounds, unit = correlation["temperature_range"].split()
        lower, upper = map(float, bounds.split("-"))
        lower = float(temperature_converter(lower, unit, config))
        upper = float(temperature_converter(upper, unit, config))
    except Exception as error:
        raise ValueError("Invalid correlation temperature range.") from error
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("Invalid correlation temperature range.")
    return lower, upper


def _evaluate(record, temperature, config):
    correlation = record["correlation"]
    try:
        _, unit = correlation["temperature_range"].split()
        calculation_temperature = temperature_converter(temperature, unit, config, backward=True)
        materials = config["materials"][record["salt"]]
        molar_mass = sum(
            fraction * config["composition"][material]
            for fraction, material in zip(record["composition"], materials)
        )
        values = ne.evaluate(
            correlation["correlation"],
            local_dict={"T": calculation_temperature, "M": molar_mass, "e": np.e},
        )
        values = convert_units(values, record["property"], correlation["unit"], config, molar_mass)
        values = np.asarray(values, dtype=float)
    except Exception as error:
        raise ValueError(f"Unable to evaluate correlation {record['formula_id']!r}.") from error
    if values.shape == ():
        values = np.full(temperature.shape, values.item(), dtype=float)
    if values.shape != temperature.shape or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"Correlation {record['formula_id']!r} produced invalid values.")
    return values


def _experiment_average(values):
    if not values:
        return None
    by_experiment = defaultdict(list)
    for experiment_id, raw, length in values:
        by_experiment[experiment_id].append((raw, length))
    experiment_means = []
    for experiment_values in by_experiment.values():
        total_length = sum(length for _, length in experiment_values)
        experiment_means.append(sum(raw * length for raw, length in experiment_values) / total_length)
    return float(sum(experiment_means) / len(experiment_means))
