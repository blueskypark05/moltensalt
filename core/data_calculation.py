from core.unit_conversion import convert_units, temperature_converter
from core.phase_geometry import composition_to_xy, convex_hull, is_inside_hull
from itertools import combinations
import math
from numbers import Real
import numpy as np
import numexpr as ne


def calculate_correlation(property_name, name, composition, correlation, config, step, temperature_bounds=None, type='raw'):
    correlation_index = correlation["index"]

    try:
        temp_range, temp_unit = correlation["temperature_range"].split()
        start_temp, end_temp = map(float, temp_range.split("-"))

        start_temp = temperature_converter(start_temp, temp_unit, config)
        end_temp = temperature_converter(end_temp, temp_unit, config)

        if temperature_bounds is not None:
            min_temp, max_temp = temperature_bounds
            start_temp = max(start_temp, min_temp)
            end_temp = min(end_temp, max_temp)

        if start_temp > end_temp:
            return None

        out_temp = np.arange(start_temp, end_temp + step / 2, step)
        calculation_temp = temperature_converter(out_temp, temp_unit, config, backward=True)
    except Exception as e:
        raise ValueError(f"Error processing temperature at {correlation_index}: {e}")

    try:
        materials = config["materials"][name]
        molar_mass = sum(composition[i] * config["composition"][materials[i]] for i in range(len(composition)))
    except Exception as e:
        raise ValueError(f"Error calculating molar mass at {correlation_index}: {e}")

    try:
        value = ne.evaluate(correlation["correlation"], local_dict={"T": calculation_temp, "M": molar_mass, "e": np.e})
    except Exception as e:
        raise ValueError(f"Error evaluating correlation at {correlation_index}: {e}")

    try:
        value = convert_units(value, property_name, correlation["unit"], config, molar_mass)
        value = np.asanyarray(value, dtype=float)

        if value.ndim == 0:
            value = np.full(out_temp.shape, value.item(), dtype=float)
        elif value.shape != out_temp.shape:
            raise ValueError("Temperature and result lengths do not match.")
        invalid = np.flatnonzero(~np.isfinite(value) | (value <= 0))
        if invalid.size:
            point = invalid[0]
            raise ValueError(
                f"Invalid value at {correlation_index}: T={out_temp[point]:g} K, value={value[point]:g}"
            )
    except Exception as e:
        raise ValueError(f"Error converting units at {correlation_index}: {e}")
    if type == 'raw':
        label = rf"{name}{composition}, {correlation_index}"
    elif type == 'correlation_raw':
        label = rf"{correlation_index}"
    return out_temp, value, label


def _validate_fitted_correlation(coeffs, model_type, temperature_bounds):
    coeffs = np.asarray(coeffs, dtype=float)
    if coeffs.ndim != 1 or not coeffs.size or not np.all(np.isfinite(coeffs)):
        raise ValueError("Fitted correlation coefficients must be finite.")
    lo, hi = temperature_bounds
    if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi:
        raise ValueError("Invalid fitted correlation temperature range.")
    if model_type == "arrhenius":
        if lo <= 0:
            raise ValueError("Arrhenius fitting requires positive temperatures in kelvin.")
        xlo, xhi = 1 / hi, 1 / lo
    elif model_type == "polynomial":
        xlo, xhi = lo, hi
    else:
        raise ValueError(f"Unsupported correlation model: {model_type}")

    center, scale = xlo / 2 + xhi / 2, (xhi - xlo) / 2
    points = [xlo, xhi]
    if scale > 0:
        polynomial = np.polynomial.Polynomial(coeffs[::-1])
        scaled = polynomial(np.polynomial.Polynomial([center, scale]))
        for root in scaled.deriv().roots():
            if abs(root.imag) <= 1e-9 and -1 < root.real < 1:
                points.append(center + scale * float(root.real))

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.polyval(coeffs, points)
        if model_type == "arrhenius":
            values = np.exp(values)
    invalid = np.flatnonzero(~np.isfinite(values) | (values <= 0))
    if invalid.size:
        index = invalid[0]
        temperature = 1 / points[index] if model_type == "arrhenius" else points[index]
        raise ValueError(
            f"Invalid fitted correlation: T={temperature:g} K, value={values[index]:g}; "
            "the representative must be finite and positive over its full temperature range."
        )


def approx_correlation(property, data, config):
    correlation_model = config["correlation_model"][property]
    model_type = correlation_model["model"]
    degree = correlation_model["degree"]

    valid = np.isfinite(data[0]) & np.isfinite(data[1])
    if np.count_nonzero(valid) < degree + 1:
        raise ValueError("No valid data points for correlation fitting.")
    if model_type == "polynomial":
        coeffs = np.polyfit(data[0][valid], data[1][valid], degree)
    elif model_type == "arrhenius":
        pos = valid & (data[0] > 0) & (data[1] > 0)
        if np.count_nonzero(pos) < degree + 1:
            raise ValueError("Not enough valid data points for Arrhenius fitting.")
        inverse = 1 / data[0][pos]
        log_values = np.log(data[1][pos])
        coeffs = np.polyfit(inverse, log_values, degree)
    else:
        raise ValueError(f"Unsupported correlation model: {model_type}")
    _validate_fitted_correlation(coeffs, model_type, (np.min(data[0]), np.max(data[0])))
    return coeffs


def calculate_raw_data(data, min_temp, max_temp, config, step=0.01):
    export_data = []
    for property_name in data.keys():
        for name in data[property_name].keys():
            x = []
            for composition in data[property_name][name].keys():
                correlation_list = data[property_name][name][composition]
                for correlation in correlation_list:
                    if not correlation["selected"]:
                        continue

                    result = calculate_correlation(property_name, name, composition, correlation, config, step, temperature_bounds=(min_temp, max_temp), type='raw')
                    if result is None:
                        continue

                    out_temp, value, label = result
                    x.append([out_temp, value, label])

            if not x:
                continue

            x.append([rf"{property_name} ({config["base_units"][property_name]})", rf"{property_name} vs temperature", [min_temp, max_temp]])
            export_data.append(x)

    return export_data

def _merge_temperature_ranges(ranges):
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([float(lo), float(hi)])
    return merged


def _temperature_metadata(values):
    temperature = values["temperature"]
    return {
        "calculation_temperature_range_K": [float(temperature[0]), float(temperature[-1])],
        "source_temperature_ranges_K": values["source_temperature_ranges_K"],
    }


def calculate_composition_series(data, config, step):
    series = {}
    for property_name in data.keys():
        property_series = series.setdefault(property_name, {})
        for name in data[property_name].keys():
            material_series = property_series.setdefault(name, {})
            for composition in data[property_name][name].keys():
                correlation_list = data[property_name][name][composition]
                source_curves = []
                y = []
                index = []
                source_ranges = []

                for correlation in correlation_list:
                    if not correlation["selected"]:
                        continue

                    result = calculate_correlation(property_name, name, composition, correlation, config, step, type='correlation_raw')
                    if result is None:
                        continue

                    out_temp, value, label = result
                    weight = correlation.get("weight")
                    if isinstance(weight, bool) or not isinstance(weight, Real) or not np.isfinite(weight) or weight < 0:
                        raise ValueError(f"Invalid weight at {correlation['index']}: {weight!r}")
                    index.append(label)
                    source_curves.append([out_temp, value, label])
                    y.append([out_temp, value, weight])
                    if weight > 0:
                        bounds, unit = correlation["temperature_range"].split()
                        source_ranges.append([
                            temperature_converter(float(bound), unit, config)
                            for bound in bounds.split("-")
                        ])

                if not y:
                    continue

                all_temp = np.arange(min(item[0][0] for item in y), max(item[0][-1] for item in y) + step / 2, step)
                weighted_sum = np.zeros_like(all_temp, dtype=float)
                weight_sum = np.zeros_like(all_temp, dtype=float)

                for item in y:
                    item_interp = np.interp(all_temp, item[0], item[1], left=np.nan, right=np.nan)
                    valid = ~np.isnan(item_interp)
                    weighted_sum[valid] += item_interp[valid] * item[2]
                    weight_sum[valid] += item[2]
                weighted_average = np.full_like(all_temp, np.nan, dtype=float)
                np.divide(weighted_sum, weight_sum, out=weighted_average, where=weight_sum > 0)
                material_series[composition] = {
                    "source_curves": source_curves,
                    "temperature": all_temp,
                    "weighted_average": weighted_average,
                    "indices": index,
                    "source_temperature_ranges_K": _merge_temperature_ranges(source_ranges),
                }

    return series


def fit_composition_correlations(series, config):
    correlations = {}

    for property_name, materials in series.items():
        property_correlations = correlations.setdefault(property_name, {})
        for name, compositions in materials.items():
            material_correlations = property_correlations.setdefault(name, {})
            for composition, values in compositions.items():
                if len(values["source_curves"]) == 1:
                    if not np.any(np.isfinite(values["weighted_average"])):
                        raise ValueError(f"No positive-weight source for {property_name} of {name}{composition}.")
                    material_correlations[composition] = None
                    continue
                try:
                    coeffs = approx_correlation(
                        property_name,
                        (values["temperature"], values["weighted_average"]),
                        config,
                    )
                except ValueError as e:
                    raise ValueError(f"Error fitting {property_name} for {name}{composition}: {e}") from e
                material_correlations[composition] = coeffs.tolist()

    return correlations


def calculate_composition_correlations(data, config, step=0.01):
    series = calculate_composition_series(data, config, step)
    return fit_composition_correlations(series, config)


def calculate_correlation_values(data, correlations, config, step=0.01):
    series = calculate_composition_series(data, config, step)
    property_values = {}

    for property_name, materials in correlations.items():
        property_values[property_name] = {}
        for name, compositions in materials.items():
            property_values[property_name][name] = {}
            for composition, coeffs in compositions.items():
                source_curves = series[property_name][name][composition]["source_curves"]
                if len(source_curves) == 1:
                    temperature, values, _ = source_curves[0]
                    if not np.any(np.isfinite(series[property_name][name][composition]["weighted_average"])):
                        raise ValueError(f"No positive-weight source for {property_name} of {name}{composition}.")
                    property_values[property_name][name][composition] = [temperature, values]
                    continue
                temperature = series[property_name][name][composition]["temperature"]
                _validate_fitted_correlation(
                    coeffs,
                    config["correlation_model"][property_name]["model"],
                    (temperature[0], temperature[-1]),
                )
                if config["correlation_model"][property_name]["model"] == "arrhenius":
                    values = np.exp(np.polyval(coeffs, 1 / temperature))
                else:
                    values = np.polyval(coeffs, temperature)
                property_values[property_name][name][composition] = [temperature, values]

    return property_values


def calculate_composition_data(data, min_temp, max_temp, config, step=0.01):
    export_data = []
    series = calculate_composition_series(data, config, step)
    correlations = fit_composition_correlations(series, config)

    for property_name, materials in series.items():
        for name, compositions in materials.items():
            for composition, values in compositions.items():
                x = values["source_curves"].copy()
                all_temp = values["temperature"]
                weighted_average = values["weighted_average"]
                index = values["indices"]

                if len(x) == 1:
                    x.append([rf"{property_name}{composition} ({config["base_units"][property_name]})", rf"{property_name} vs temperature", [min_temp, max_temp], str(', '.join(index)), _temperature_metadata(values)])
                    export_data.append(x)
                    continue

                x.append([all_temp, weighted_average, rf"weighted average"])
                coeffs = correlations[property_name][name][composition]
                if config["correlation_model"][property_name]["model"] == "arrhenius":
                    correlation_value = np.exp(np.polyval(coeffs, 1 / all_temp))
                else:
                    correlation_value = np.polyval(coeffs, all_temp)
                x.append([all_temp, correlation_value, rf"fitted correlation"])
                std = np.sqrt(np.nanmean((weighted_average - correlation_value) ** 2))
                x.append([all_temp, correlation_value + 2 * std, correlation_value - 2 * std])
                x.append([rf"{property_name}{composition} ({config["base_units"][property_name]})", rf"{property_name} vs temperature", [min_temp, max_temp], str(', '.join(index)), _temperature_metadata(values)])
                export_data.append(x)

    return export_data

def _validate_composition(name, composition, config):
    materials = config["materials"].get(name)
    if materials is None:
        raise ValueError(f"Unknown salt system: {name}")
    try:
        values = tuple(composition)
    except TypeError as e:
        raise ValueError("Composition must be a sequence.") from e
    if len(values) != len(materials):
        raise ValueError("Composition length does not match the salt-system definition.")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0 or value > 1 for value in values):
        raise ValueError("Composition values must be finite real numbers between 0 and 1.")
    if not math.isclose(math.fsum(values), 1, abs_tol=1e-9):
        raise ValueError("Composition must sum to 1.")
    return values


def _validate_fractions(fractions):
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in fractions):
        raise ValueError("Interpolation coefficients must be finite and between 0 and 1.")
    if not math.isclose(math.fsum(fractions), 1, abs_tol=1e-9):
        raise ValueError("Interpolation coefficients must sum to 1.")


def calculation_new_composition_correlation(data, config, new_composition, step=0.01):
    try:
        property_name, name, composition = new_composition
    except ValueError as e:
        raise ValueError(f"Error in parsing new composition: {e}")
    composition = _validate_composition(name, composition, config)

    composition_list = [
        composition
        for composition, correlations in data[property_name][name].items()
        if any(correlation["selected"] for correlation in correlations)
    ]
    if not composition_list:
        raise ValueError("No selected correlations are available for the new composition calculation.")

    if composition in composition_list:
        selected_data = {property_name: {name: {composition: data[property_name][name][composition]}}}
        correlations = calculate_composition_correlations(selected_data, config, step)
        property_values = calculate_correlation_values(selected_data, correlations, config, step)
        temperature, values = property_values[property_name][name][composition]
        return temperature, values, [values], [composition], (temperature[0], temperature[-1])

    composition_num = len(composition_list[0])
    
    if len(composition_list) < composition_num:
        raise ValueError(f"At least {composition_num} compositions are required for interpolation.")
    
    composition_list.sort(key=lambda x: x[0])

    if composition_num == 2:
        if composition[0] < composition_list[0][0] or composition[0] > composition_list[-1][0]:
            raise ValueError("The new composition is out of the range of existing compositions.")

        for i in range(len(composition_list) - 1):
            if composition_list[i][0] <= composition[0] <= composition_list[i + 1][0]:
                neighbor_compositions = [composition_list[i], composition_list[i + 1]]
                break
    elif composition_num == 3:
        target_point = composition_to_xy(composition)
        selected_triangle = None
        smallest_max_distance = None

        for triangle in combinations(composition_list, 3):
            triangle_points = [composition_to_xy(item) for item in triangle]
            triangle_hull = convex_hull(triangle_points)
            if len(triangle_hull) != 3 or not is_inside_hull(target_point, triangle_hull):
                continue

            max_distance = max(np.linalg.norm(np.subtract(composition, item)) for item in triangle)
            if smallest_max_distance is None or max_distance < smallest_max_distance:
                selected_triangle = triangle
                smallest_max_distance = max_distance

        if selected_triangle is None:
            raise ValueError("The new composition is outside the range of existing compositions.")

        neighbor_compositions = list(selected_triangle)
    else:
        raise ValueError("New composition interpolation is available only for binary and ternary salts.")

    selected_data = {property_name: {name: {comp: data[property_name][name][comp] for comp in neighbor_compositions}}}
    correlations = calculate_composition_correlations(selected_data, config, step)
    property_values = calculate_correlation_values(selected_data, correlations, config, step)

    if composition_num == 2:
        first_composition, second_composition = neighbor_compositions
        first_temp, first_values = property_values[property_name][name][first_composition]
        second_temp, second_values = property_values[property_name][name][second_composition]

        min_temp = max(first_temp[0], second_temp[0])
        max_temp = min(first_temp[-1], second_temp[-1])
        if min_temp >= max_temp:
            raise ValueError("The neighboring compositions have no common temperature range.")

        all_temp = np.arange(min_temp, max_temp + step / 2, step)
        first_values = np.interp(all_temp, first_temp, first_values)
        second_values = np.interp(all_temp, second_temp, second_values)

        first_fraction = (second_composition[0] - composition[0]) / (second_composition[0] - first_composition[0])
        _validate_fractions((first_fraction, 1 - first_fraction))
        interpolated_values = first_fraction * first_values + (1 - first_fraction) * second_values
        values = [first_values, second_values]
    elif composition_num == 3:
        first_composition, second_composition, third_composition = neighbor_compositions
        first_temp, first_values = property_values[property_name][name][first_composition]
        second_temp, second_values = property_values[property_name][name][second_composition]
        third_temp, third_values = property_values[property_name][name][third_composition]

        min_temp = max(first_temp[0], second_temp[0], third_temp[0])
        max_temp = min(first_temp[-1], second_temp[-1], third_temp[-1])
        if min_temp >= max_temp:
            raise ValueError("The neighboring compositions have no common temperature range.")

        all_temp = np.arange(min_temp, max_temp + step / 2, step)
        first_values = np.interp(all_temp, first_temp, first_values)
        second_values = np.interp(all_temp, second_temp, second_values)
        third_values = np.interp(all_temp, third_temp, third_values)

        first_point = composition_to_xy(first_composition)
        second_point = composition_to_xy(second_composition)
        third_point = composition_to_xy(third_composition)
        target_point = composition_to_xy(composition)
        denominator = (
            (second_point[1] - third_point[1]) * (first_point[0] - third_point[0])
            + (third_point[0] - second_point[0]) * (first_point[1] - third_point[1]))
        if np.isclose(denominator, 0):
            raise ValueError("The selected compositions do not form a valid interpolation triangle.")

        first_fraction = (
            (second_point[1] - third_point[1]) * (target_point[0] - third_point[0])
            + (third_point[0] - second_point[0]) * (target_point[1] - third_point[1])
        ) / denominator
        second_fraction = (
            (third_point[1] - first_point[1]) * (target_point[0] - third_point[0])
            + (first_point[0] - third_point[0]) * (target_point[1] - third_point[1])
        ) / denominator
        third_fraction = 1 - first_fraction - second_fraction
        _validate_fractions((first_fraction, second_fraction, third_fraction))
        interpolated_values = (
            first_fraction * first_values
            + second_fraction * second_values
            + third_fraction * third_values)
        values = [first_values, second_values, third_values]
    invalid = np.flatnonzero(~np.isfinite(interpolated_values) | (interpolated_values <= 0))
    if invalid.size:
        point = invalid[0]
        raise ValueError(f"Invalid interpolated value: T={all_temp[point]:g} K, value={interpolated_values[point]:g}")
    return all_temp, interpolated_values, values, neighbor_compositions, (min_temp, max_temp)

def calculate_new_composition_data(data, min_temp, max_temp, config, new_composition, step=0.01):
    try:
        all_temp, interpolated_values, neighbor_values, neighbor_compositions, common_temperature_range = calculation_new_composition_correlation(data, config, new_composition, step)
    except ValueError as e:
        raise ValueError(f"Error in calculating new composition data: {e}")
    property_name, name, composition = new_composition
    selected_data = {property_name: {name: {comp: data[property_name][name][comp] for comp in neighbor_compositions}}}
    series = calculate_composition_series(selected_data, config, step)[property_name][name]
    metadata = {
        "neighbor_compositions": neighbor_compositions,
        "common_temperature_range_K": common_temperature_range,
        "calculation_temperature_range_K": list(map(float, common_temperature_range)),
        "source_support_by_composition": [
            {"composition": list(comp), **_temperature_metadata(series[comp])}
            for comp in neighbor_compositions
        ],
    }
    x = []
    for i in range(len(neighbor_values)):
        if neighbor_compositions[i] == tuple(composition):
            continue
        x.append([all_temp, neighbor_values[i], rf"{name}{neighbor_compositions[i]}"])
    x.append([all_temp, interpolated_values, rf"{name}{composition}"])
    x.append([rf"{property_name}{composition} ({config["base_units"][property_name]})", rf"{property_name} vs temperature", [min_temp, max_temp], metadata])
    return [x]
