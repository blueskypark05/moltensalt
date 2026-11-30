from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path
from numbers import Real
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from core.config import load_config
from core.data_audit import _row, LEVEL
from core.data_calculation import (_evaluate_fitted_correlation, _supported_mask,
    calculation_new_composition_correlation, calculate_composition_correlations,
    calculate_composition_series, calculate_correlation, _common_ranges, _validate_fractions, _resolve_step, _grid)
from core.make_tree import make_tree
from core.input_schema import _temperature_range, _normalized_thermal, _record_metadata


class correlation:
    _UNCERTAINTY_ASSUMPTIONS = [
        "provided_values_are_standard",
        "source_independence_assumed",
        "composition_endpoint_independence_assumed",
    ]

    def __init__(self, case=None):
        self.config = load_config()
        self.case = case
        self.excluded = []
        self.excluded_files = self.excluded
        self.filelist, self.records_by_file, self._cache = [], [], {}
        self._uq_source_cache, self._uq_fit_cache = {}, {}
        if case is None:
            self._load_all()
        else:
            self._load_case(Path(case))

    def _load_all(self):
        for path in sorted((_HERE / "source").glob("*.json")):
            try:
                with path.open(encoding="utf-8") as stream:
                    raw = json.load(stream)
                excluded_before = len(self.excluded)
                records = self._filtered_records(path, raw)
                if not records:
                    continue
                self.filelist.append(str(path))
                self.records_by_file.append(records)
            except Exception as error:
                self.excluded.append({"path": str(path), "reason": str(error)})
        self._build()

    def _filtered_records(self, path, raw):
        if not isinstance(raw, dict) or not isinstance(raw.get("experiment"), list):
            raise ValueError("JSON structure failed: experiment must be a list")
        exported = []
        for experiment_index, experiment in enumerate(raw["experiment"], start=1):
            if not isinstance(experiment, dict) or not isinstance(experiment.get("composition"), list):
                raise ValueError("JSON structure failed: each experiment must contain a composition list")
            for composition_index, composition in enumerate(experiment["composition"], start=1):
                if not isinstance(composition, dict) or not isinstance(composition.get("thermal_properties"), list):
                    raise ValueError("JSON structure failed: each composition must contain thermal_properties")
                for thermal_index, thermal in enumerate(composition["thermal_properties"], start=1):
                    if not isinstance(thermal, dict) or thermal.get("property") not in self.config["properties"]:
                        continue
                    try:
                        normalized = _normalized_thermal(thermal)
                    except ValueError as error:
                        self.excluded.append({"path": str(path), "record_index": len(exported) + 1,
                            "reason": f"input normalization failed: {error}"})
                        continue
                    audit = _row(path.name, experiment, composition, normalized, self.config)
                    if LEVEL.get(audit["status"], 2) >= LEVEL["수정 필요"]:
                        self.excluded.append({"path": str(path), "record_index": len(exported) + 1,
                            "reason": f"{audit['status']}: {audit['issues']}"})
                        continue
                    source_name = experiment["name"]
                    alias = self.config.get("material_aliases", {}).get(source_name, {})
                    name = alias.get("canonical", source_name)
                    values = [composition[m] if m in composition else 0 for m in self.config["materials"][name]]
                    metadata = _record_metadata(path, raw, experiment, composition, normalized,
                                                normalized.get("quality"), experiment_index,
                                                composition_index, thermal_index)
                    exported.append([[normalized["property"], name, [composition["unit"], values]], {
                        "source": raw.get("source", ""), "correlation": normalized["value"],
                        "unit": normalized["unit"], "temperature_range": normalized["temperature_range"],
                        "weight": normalized.get("weight", 100), **metadata}])
        return exported

    @staticmethod
    def _record_key(record):
        fields = ("source_file", "record_index", "property", "material", "composition",
                  "correlation", "unit", "temperature_range", "weight")
        return json.dumps({field: record.get(field) for field in fields},
                          ensure_ascii=False, sort_keys=True)

    @staticmethod
    def _state_records(data, files):
        result = []
        for prop, materials in data.items():
            for salt, compositions in materials.items():
                for composition, curves in compositions.items():
                    for curve in curves:
                        index = curve.get("index", "")
                        try:
                            source_file = files[int(str(index).split("-", 1)[0]) - 1]
                        except (IndexError, ValueError):
                            source_file = ""
                        result.append({"source_file": source_file, "record_index": index,
                            "property": prop, "material": salt, "composition": list(composition),
                            "correlation": curve.get("correlation"), "unit": curve.get("unit"),
                            "temperature_range": curve.get("temperature_range"),
                            "weight": curve.get("weight"), "selected": curve.get("selected", False),
                            "source_id": curve.get("source_id", ""), "experiment_id": curve.get("experiment_id", ""),
                            "composition_id": curve.get("composition_id", ""), "formula_id": curve.get("formula_id", ""),
                            "n_points": curve.get("n_points"),
                            "raw_quality": curve.get("raw_quality"), "quality_status": curve.get("quality_status"),
                            "raw_temperature_range": curve.get("raw_temperature_range"),
                            "raw_temperature_unit": curve.get("raw_temperature_unit")})
        return result

    def _load_case(self, path):
        try:
            with path.open(encoding="utf-8") as stream:
                state = json.load(stream)
            files, saved, records = state["files"], state["records_by_file"], state["records"]
            if (not isinstance(files, list) or not isinstance(saved, list) or not isinstance(records, list)
                    or len(files) != len(saved) or any(not isinstance(item, str) for item in files)):
                raise ValueError("Invalid state file.")
            data = make_tree(saved, self.config, files)
            current = self._state_records(data, files)
            if Counter(self._record_key(item) for item in current) != Counter(self._record_key(item) for item in records):
                raise ValueError("Saved records do not match records_by_file.")
            selected = {}
            for item in records:
                selected.setdefault(self._record_key(item), []).append(bool(item.get("selected", False)))
            for item, curve in zip(current, self._curves_from(data)):
                curve["selected"] = selected[self._record_key(item)].pop(0)
            self.filelist, self.records_by_file = files, saved
            self._case_temperature = state.get("temperature_range", ["", ""])
            self._build(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Unable to load case state: {error}") from error

    def _build(self, data=None):
        self.data = data if data is not None else make_tree(self.records_by_file, self.config, self.filelist)
        if self.case is None:
            for curve in self._curves():
                curve["selected"] = True
        self._all_unselected = not any(curve.get("selected") for curve in self._curves())

    def _curves(self):
        yield from self._curves_from(self.data)

    @staticmethod
    def _curves_from(data):
        for materials in data.values():
            for compositions in materials.values():
                for curves in compositions.values():
                    yield from curves

    def _validate(self, prop, salt, composition):
        if prop not in self.config["properties"]:
            raise ValueError(f"Unknown property: {prop!r}")
        if np.isscalar(composition) and not isinstance(composition, (str, bytes, bool)):
            values = [composition]
        else:
            try:
                values = list(composition)
            except TypeError as error:
                raise ValueError("Composition must be a sequence.") from error
        source_salt = salt
        alias = self.config.get("material_aliases", {}).get(source_salt, {})
        salt = alias.get("canonical", source_salt)
        materials = self.config["materials"].get(salt)
        if materials is None:
            raise ValueError(f"Unknown salt system: {salt!r}")
        zero = set(alias.get("zero_components", []))
        active_materials = [material for material in materials if material not in zero]
        if len(values) != len(active_materials) - 1:
            raise ValueError("Public composition input must contain n-1 fractions.")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0 or v > 1 for v in values):
            raise ValueError("Composition values must be finite real numbers between 0 and 1.")
        values = [float(v) for v in values]
        if sum(values) > 1 + 1e-9:
            raise ValueError("Composition fractions exceed 1.")
        values.append(1 - sum(values))
        if zero:
            source_parts = [part for part in source_salt.split("-") if part in active_materials]
            supplied = dict(zip(source_parts, values))
            values = [0 if material in zero else supplied.get(material, 0) for material in materials]
        return salt, tuple(values)

    def _resolve_existing(self, prop, salt, composition):
        keys = [key for key, curves in self.data.get(prop, {}).get(salt, {}).items()
                if any(curve.get("selected", False) for curve in curves)]
        if composition in keys:
            return composition
        near = [key for key in keys if len(key) == len(composition) and np.allclose(key, composition, rtol=0, atol=1e-9)]
        if len(near) == 1:
            return near[0]
        digits = self.config.get("composition_rounding_digits", False)
        if digits is not False:
            rounded = tuple(round(value, digits) for value in composition)
            near = [key for key in keys if tuple(round(value, digits) for value in key) == rounded]
            if len(near) > 1:
                raise ValueError("Composition matches multiple rounded source compositions.")
            if len(near) == 1:
                return near[0]
        return composition

    @staticmethod
    def _ranges(series):
        return [list(map(float, item)) for item in series["source_temperature_ranges_K"]]

    def _case_ranges(self, ranges):
        requested = getattr(self, "_case_temperature", ["", ""])
        try:
            if not isinstance(requested, list) or len(requested) != 2 or any(str(item).strip() == "" for item in requested):
                return ranges
            lo, hi = float(requested[0]), float(requested[1])
            if not np.isfinite([lo, hi]).all() or lo >= hi:
                return ranges
        except (TypeError, ValueError):
            return ranges
        return [[max(left, lo), min(right, hi)] for left, right in ranges if max(left, lo) <= min(right, hi)]

    def _evaluate(self, prop, salt, composition):
        key = (prop, salt, composition)
        if key in self._cache:
            return self._cache[key]
        selected = {prop: {salt: {}}}
        if prop in self.data and salt in self.data[prop]:
            for comp, curves in self.data[prop][salt].items():
                if any(item.get("selected", False) for item in curves):
                    selected[prop][salt][comp] = curves
        if not selected[prop][salt]:
            raise ValueError(f"No selected data for {prop!r} and {salt!r}.")
        if composition in selected[prop][salt]:
            selected[prop][salt] = {composition: selected[prop][salt][composition]}
            series = calculate_composition_series(selected, self.config, 0.01)[prop][salt][composition]
            coeffs = calculate_composition_correlations(selected, self.config, 0.01)[prop][salt][composition]
            result = {"kind": "exact", "series": series, "coeffs": coeffs,
                      "model": self.config["correlation_model"][prop]["model"]}
        else:
            raw = calculation_new_composition_correlation(selected, self.config, (prop, salt, composition), 0.01)
            neighbor_data = {prop: {salt: {comp: selected[prop][salt][comp] for comp in raw[3]}}}
            neighbor_series = calculate_composition_series(neighbor_data, self.config, 0.01)[prop][salt]
            ranges = _common_ranges([neighbor_series[comp]["source_temperature_ranges_K"] for comp in raw[3]])
            coefficients = calculate_composition_correlations(neighbor_data, self.config, 0.01)[prop][salt]
            neighbors = raw[3]
            if len(neighbors) == 2:
                axis = int(np.argmax(np.abs(np.subtract(neighbors[0], neighbors[1]))))
                first = (neighbors[1][axis] - composition[axis]) / (neighbors[1][axis] - neighbors[0][axis])
                weights = _validate_fractions((first, 1 - first))
            elif len(neighbors) == 3:
                matrix = np.array([[neighbors[0][0], neighbors[0][1], 1],
                                   [neighbors[1][0], neighbors[1][1], 1],
                                   [neighbors[2][0], neighbors[2][1], 1]], float).T
                weights = _validate_fractions(tuple(np.linalg.solve(matrix, np.r_[composition[:2], 1])))
            else:
                raise ValueError("Unsupported interpolation neighbor count.")
            result = {"kind": "new", "raw": raw, "ranges": ranges,
                      "coeffs": [coefficients[comp] for comp in neighbors], "weights": tuple(weights),
                      "model": self.config["correlation_model"][prop]["model"],
                      "neighbor_ranges": [neighbor_series[comp]["source_temperature_ranges_K"] for comp in neighbors]}
        self._cache[key] = result
        return result

    @staticmethod
    def _absolute_factor(prop):
        return {"density": .001, "heat capacity": .001,
                "surface tension": 1000., "viscosity": 1.,
                "thermal conductivity": 1.}[prop]

    def _quality_u(self, prop, curve, value):
        quality = curve.get("raw_quality")
        if curve.get("quality_status") == "invalid" or not isinstance(quality, dict):
            return None, "invalid"
        total = quality.get("u_total")
        if total is not None:
            components = [total]
            status = "complete"
        else:
            components = [quality.get("u_measurement"), quality.get("u_fit")]
            components = [item for item in components if item is not None]
            status = "complete" if len(components) == 2 else ("partial" if len(components) == 1 else "unavailable")
        values = []
        for item in components:
            if (not isinstance(item, dict) or item.get("type") not in {"relative", "absolute_SI"}
                    or not isinstance(item.get("value"), Real) or isinstance(item.get("value"), bool)):
                return None, "invalid"
            amount = float(item["value"])
            if not np.isfinite(amount) or amount < 0:
                return None, "invalid"
            if item["type"] == "relative":
                amount *= abs(value)
            else:
                amount *= self._absolute_factor(prop)
            values.append(amount)
        if not values:
            return None, status
        return float(np.sqrt(np.sum(np.square(values)))), status

    def _fit_r(self, prop, salt, composition, curves, coeffs, model):
        key = (prop, salt, composition, tuple(np.asarray(coeffs, float)), model)
        cache = getattr(self, "_uq_fit_cache", {})
        if key in cache:
            return cache[key]
        data = {prop: {salt: {composition: curves}}}
        series = calculate_composition_series(data, self.config, .01)[prop][salt][composition]
        valid = np.isfinite(series["weighted_average"]) & (series["weighted_average"] != 0)
        predicted = _evaluate_fitted_correlation(coeffs, model, series["temperature"])
        valid &= np.isfinite(predicted)
        r = float(np.sqrt(np.mean(((series["weighted_average"][valid] - predicted[valid]) /
                                   series["weighted_average"][valid]) ** 2))) if np.any(valid) else np.nan
        if np.isfinite(r) and r < 1e-15:
            r = 0.0
        cache[key] = r
        self._uq_fit_cache = cache
        return r

    def _curve_uncertainty(self, prop, salt, composition, curves, temperatures, series):
        temperatures = np.asarray(temperatures, dtype=float)
        source_u = np.full(temperatures.shape, np.nan)
        known = np.zeros(temperatures.shape, dtype=bool)
        partial = np.zeros(temperatures.shape, dtype=bool)
        weighted_sum = np.zeros(temperatures.shape)
        weight_sum = np.zeros(temperatures.shape)
        values_by_curve = []
        source_count = 0
        for curve in curves:
            if not curve.get("selected", False) or not isinstance(curve.get("weight", 100), Real) or curve.get("weight", 100) <= 0:
                continue
            try:
                cache = getattr(self, "_uq_source_cache", {})
                key = (prop, salt, composition, curve.get("index", id(curve)))
                if key not in cache:
                    cache[key] = calculate_correlation(prop, salt, composition, curve, self.config, .01, type="correlation_raw")
                    self._uq_source_cache = cache
                out_t, out_y, _ = cache[key]
            except Exception:
                continue
            query = temperatures.copy()
            query[(query < out_t[0]) & (query >= out_t[0] - 1e-9)] = out_t[0]
            query[(query > out_t[-1]) & (query <= out_t[-1] + 1e-9)] = out_t[-1]
            y = np.interp(query, out_t, out_y, left=np.nan, right=np.nan)
            values_by_curve.append((curve, y))
            source_count += 1
            valid = np.isfinite(y)
            weighted_sum[valid] += y[valid] * float(curve.get("weight", 100))
            weight_sum[valid] += float(curve.get("weight", 100))
        weighted_average = np.full(temperatures.shape, np.nan)
        np.divide(weighted_sum, weight_sum, out=weighted_average, where=weight_sum > 0)
        accum = np.zeros(temperatures.shape)
        denom = np.zeros(temperatures.shape)
        grouped = {}
        for curve, y in values_by_curve:
            valid = np.isfinite(y) & (weight_sum > 0)
            u = np.full(temperatures.shape, np.nan)
            for index in np.flatnonzero(valid):
                one, status = self._quality_u(prop, curve, y[index])
                if one is not None:
                    u[index] = one
                if status != "complete":
                    partial[index] = True
            w = float(curve.get("weight", 100))
            normalized = np.divide(w, weight_sum, out=np.zeros_like(weight_sum), where=weight_sum > 0)
            known_u = np.isfinite(u)
            group = curve.get("experiment_id", curve.get("source_id", curve.get("index", id(curve))))
            group_values = grouped.setdefault(group, np.zeros(temperatures.shape))
            group_values[known_u] += normalized[known_u] * u[known_u]
            denom[known_u] += normalized[known_u]
        for group_values in grouped.values():
            accum += group_values ** 2
        known = denom > 0
        source_u[known] = np.sqrt(accum[known])
        complete = known & ~partial & (denom >= 1 - 1e-12) & (source_count > 0)
        return source_u, weighted_average, complete, known

    def _uncertainty_exact(self, prop, salt, composition, cached, temperatures):
        series, coeffs, model = cached["series"], cached["coeffs"], cached["model"]
        curves = self.data[prop][salt][composition]
        source_u, weighted_average, complete, known = self._curve_uncertainty(
            prop, salt, composition, curves, temperatures, series)
        curves = self.data[prop][salt][composition]
        r = self._fit_r(prop, salt, composition, curves, coeffs, model)
        rep = _evaluate_fitted_correlation(coeffs, model, np.asarray(temperatures, float))
        repfit = r * np.abs(rep) if np.isfinite(r) else np.full_like(rep, np.nan)
        u = np.where(known, np.hypot(source_u, repfit), np.nan)
        status = np.where(~known, "unavailable", np.where(complete, "complete", "partial"))
        return u, status

    def _uncertainty_new(self, prop, salt, cached, temperatures):
        raw, weights, model, neighbor_ranges = cached["raw"], cached["weights"], cached["model"], cached["neighbor_ranges"]
        neighbors = raw[3]
        parts, statuses = [], []
        for neighbor, coeff, ranges in zip(neighbors, cached["coeffs"], neighbor_ranges):
            endpoint = {"kind": "exact", "series": {"source_temperature_ranges_K": ranges},
                        "coeffs": coeff, "model": model}
            part, status = self._uncertainty_exact(prop, salt, neighbor, endpoint, temperatures)
            parts.append(part)
            statuses.append(status)
        u = np.zeros(np.asarray(temperatures).shape, float)
        known = np.zeros(u.shape, bool)
        partial = np.zeros(u.shape, bool)
        for weight, part, status in zip(weights, parts, statuses):
            if float(weight) == 0:
                continue
            finite = np.isfinite(part)
            u[finite] += (float(weight) * part[finite]) ** 2
            known |= finite
            partial |= status != "complete"
        u = np.sqrt(u)
        u[~known] = np.nan
        return u, np.where(~known, "unavailable", np.where(partial, "partial", "complete"))

    def property(self, property_name, salt, composition, T=None, step=None):
        if step is not None:
            _resolve_step(1, 2, step)
        if self._all_unselected:
            raise ValueError("The case contains no selected correlations.")
        salt, composition = self._validate(property_name, salt, composition)
        composition = self._resolve_existing(property_name, salt, composition)
        cached = self._evaluate(property_name, salt, composition)
        if T is None:
            if cached["kind"] == "exact":
                series = cached["series"]
                temperature = np.asarray(series["temperature"], float)
                value = _evaluate_fitted_correlation(cached["coeffs"], cached["model"], temperature)
                ranges = self._ranges(series)
                value[~_supported_mask(temperature, ranges)] = np.nan
            else:
                result = cached["raw"]
                temperature, value = np.asarray(result[0], float), np.asarray(result[1], float)
                ranges = [list(map(float, item)) for item in cached["ranges"]]
                value[~_supported_mask(temperature, ranges)] = np.nan
            ranges = self._case_ranges(ranges)
            if not ranges:
                raise ValueError("The case temperature range has no supported overlap.")
            resolved_step = _resolve_step(ranges[0][0], ranges[-1][1], step)
            temperature = np.concatenate([_grid(lo, hi, resolved_step) for lo, hi in ranges])
            if cached["kind"] == "exact":
                value = _evaluate_fitted_correlation(cached["coeffs"], cached["model"], temperature)
            else:
                value = np.zeros(temperature.shape, float)
                for coeff, weight, neighbor_ranges in zip(cached["coeffs"], cached["weights"], cached["neighbor_ranges"]):
                    part = _evaluate_fitted_correlation(coeff, cached["model"], temperature)
                    part[~_supported_mask(temperature, neighbor_ranges)] = np.nan
                    value += weight * part
            keep = np.zeros(temperature.shape, dtype=bool)
            for lo, hi in ranges:
                keep |= (temperature >= lo) & (temperature <= hi)
            temperature, value = temperature[keep], value[keep]
            if not temperature.size:
                raise ValueError("The case temperature range has no supported overlap.")
        else:
            temperature = np.asarray([T] if np.isscalar(T) else T, dtype=float)
            if temperature.ndim != 1 or not np.all(np.isfinite(temperature)):
                raise ValueError("T must be a finite scalar or one-dimensional array.")
            if cached["kind"] == "exact":
                series = cached["series"]
                ranges = self._ranges(series)
                value = _evaluate_fitted_correlation(cached["coeffs"], cached["model"], temperature)
                value[~_supported_mask(temperature, ranges)] = np.nan
            else:
                result = cached["raw"]
                ranges = [list(map(float, item)) for item in cached["ranges"]]
                value = np.zeros(temperature.shape, float)
                for coeff, weight, neighbor_ranges in zip(cached["coeffs"], cached["weights"], cached["neighbor_ranges"]):
                    part = _evaluate_fitted_correlation(coeff, cached["model"], temperature)
                    part[~_supported_mask(temperature, neighbor_ranges)] = np.nan
                    value += weight * part
                value[~_supported_mask(temperature, ranges)] = np.nan
            if np.any(~np.isfinite(value)):
                raise ValueError("Requested temperature is outside the supported range or in a data gap.")
        uncertainty, status_by_temperature = (self._uncertainty_exact(property_name, salt, composition, cached, temperature)
                                              if cached["kind"] == "exact" else
                                              self._uncertainty_new(property_name, salt, cached, temperature))
        unique_status = set(map(str, status_by_temperature))
        overall = "complete" if unique_status == {"complete"} else (
            "unavailable" if unique_status == {"unavailable"} else "partial")
        return {"T": temperature.copy(), "value": np.asarray(value, float).copy(),
            "uncertainty": np.asarray(uncertainty, float).copy(),
            "unit": self.config["base_units"][property_name].strip("$"),
            "uncertainty_status": overall,
            "uncertainty_status_by_temperature": list(map(str, status_by_temperature)),
            "uncertainty_assumptions": list(self._UNCERTAINTY_ASSUMPTIONS),
            "valid_temperature_ranges_K": ranges}


corretion = correlation
