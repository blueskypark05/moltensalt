import ast
import csv
import json
import math
import re
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.unit_conversion import convert_units


TARGET_PROPERTIES = {
    "density",
    "viscosity",
    "heat capacity",
    "thermal conductivity",
    "surface tension",
}
RANGE = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*-\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(C|°C|K)\s*$"
)
LEVEL = {"사용 가능": 0, "검토 필요": 1, "수정 필요": 2, "제외 후보": 3}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _formula_value(text, temperature, molar_mass):
    if not isinstance(text, str) or len(text) > 500:
        raise ValueError("formula is missing or too long")
    tree = ast.parse(text, mode="eval")

    def visit(node):
        if isinstance(node, ast.Constant) and _number(node.value):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in {"T", "M", "e"}:
            return {"T": temperature, "M": molar_mass, "e": math.e}[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            else:
                value = left ** right
            if not math.isfinite(value) or abs(value) > 1e300:
                raise ValueError("formula result is not finite")
            return value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"exp", "log", "sqrt"}:
            if len(node.args) != 1 or node.keywords:
                raise ValueError("invalid function arguments")
            value = {"exp": math.exp, "log": math.log, "sqrt": math.sqrt}[node.func.id](visit(node.args[0]))
            if not math.isfinite(value):
                raise ValueError("formula result is not finite")
            return value
        raise ValueError("formula uses an unsupported expression")

    return visit(tree.body)


def _temperature_range(value):
    if not isinstance(value, str):
        raise ValueError("temperature_range is missing")
    match = RANGE.match(value)
    if not match:
        raise ValueError("temperature_range must be 'start-end C', 'start-end °C', or 'start-end K'")
    start, end = float(match.group(1)), float(match.group(2))
    if start >= end:
        raise ValueError("temperature range must increase")
    return start, end, match.group(3)


def _molar_mass(name, composition, config):
    materials = config["materials"][name]
    return sum(composition[material] * config["composition"][material] for material in materials)


def _row(file_name, experiment, composition, thermal, config):
    issues = []
    status = "사용 가능"

    def flag(level, message):
        nonlocal status
        issues.append(message)
        if LEVEL[level] > LEVEL[status]:
            status = level

    source_name = experiment.get("name") if isinstance(experiment, dict) else None
    alias = config.get("material_aliases", {}).get(source_name, {})
    name = alias.get("canonical", source_name)
    zero_components = set(alias.get("zero_components", []))
    property_name = thermal.get("property") if isinstance(thermal, dict) else None
    unit = thermal.get("unit") if isinstance(thermal, dict) else None
    record = {
        "file": file_name,
        "experiment_index": "",
        "composition_index": "",
        "thermal_property_index": "",
        "experiment_id": experiment.get("id", "") if isinstance(experiment, dict) else "",
        "composition_id": composition.get("id", "") if isinstance(composition, dict) else "",
        "property": property_name or "",
        "salt_system": name or "",
        "unit": unit or "",
        "converted_unit": config["base_units"].get(property_name, ""),
        "temperature_range": thermal.get("temperature_range", "") if isinstance(thermal, dict) else "",
        "formula": thermal.get("value", "") if isinstance(thermal, dict) else "",
        "status": "",
        "issues": "",
        "sample_values": "",
    }
    if name not in config["materials"]:
        flag("수정 필요", f"unknown salt system: {name!r}; add it to setting.json only after review")
        record["status"], record["issues"] = status, "; ".join(issues)
        return record

    materials = config["materials"][name]
    extra = set(composition) - {"id", "unit", "thermal_properties", "comment"} - set(materials)
    if extra:
        flag("검토 필요", "unknown composition fields: " + ", ".join(sorted(extra)))
    values = {}
    for material in materials:
        value = composition.get(material)
        if value is None and material in zero_components:
            value = 0
        if not _number(value):
            flag("수정 필요", f"invalid or missing composition for {material}")
        else:
            values[material] = float(value)
    composition_unit = composition.get("unit")
    expected = {"mole fraction": 1.0, "mass fraction": 1.0, "weight percent": 100.0}
    if composition_unit not in expected:
        flag("수정 필요", f"unknown composition unit: {composition_unit!r}; add only after review")
    elif len(values) == len(materials):
        total = sum(values.values())
        if any(value < 0 for value in values.values()):
            flag("수정 필요", f"composition contains a negative fraction ({composition_unit})")
        elif total <= 0:
            flag("수정 필요", f"composition sum is {total:g}, expected {expected[composition_unit]:g} ({composition_unit})")
        elif not math.isclose(total, expected[composition_unit], rel_tol=0, abs_tol=1e-12):
            flag("검토 필요", f"composition sum is {total:g}, expected {expected[composition_unit]:g} ({composition_unit})")

    if unit not in config["units"].get(property_name, {}):
        flag("수정 필요", f"unknown {property_name} unit: {unit!r}; add it to setting.json only after review")
    try:
        start, end, temperature_unit = _temperature_range(thermal.get("temperature_range"))
    except (TypeError, ValueError) as error:
        flag("수정 필요", str(error))
        start = end = temperature_unit = None

    if not issues or all("composition sum" in issue or "unknown composition fields" in issue for issue in issues):
        try:
            molar_mass = _molar_mass(name, values, config)
            samples = [start + (end - start) * index / 100 for index in range(101)]
            converted = []
            for index, temperature in enumerate(samples):
                value = _formula_value(thermal.get("value"), temperature, molar_mass)
                value = float(convert_units(value, property_name, unit, config, molar_mass))
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"non-positive or non-finite value at T={temperature:g} {temperature_unit}")
                if index in {0, 50, 100}:
                    converted.append(f"{temperature:g} {temperature_unit}={value:.6g}")
            record["sample_values"] = "101 points checked; " + " | ".join(converted)
        except Exception as error:
            flag("수정 필요", f"formula, conversion, or sample check failed: {error}")

    record["status"], record["issues"] = status, "; ".join(issues)
    return record


def audit(file_paths=None, source_dir=None, config_path=None, review_path=None):
    from core.input_schema import _normalized_thermal
    root = Path(__file__).resolve().parents[1]
    source_dir = Path(source_dir or root / "source")
    config_path = Path(config_path or root / "config" / "setting.json")
    review_path = Path(review_path or source_dir / "review" / "review.csv")
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    rows = []
    paths = [Path(path) for path in file_paths] if file_paths is not None else sorted(source_dir.glob("*.json"))
    for path in paths:
        path_key = str(path.resolve())
        try:
            with path.open(encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise ValueError("top-level JSON value must be an object")
            for key in ("source", "url", "experiment"):
                if key not in data:
                    raise ValueError(f"missing top-level key: {key}")
            if not isinstance(data["experiment"], list):
                raise ValueError("experiment must be a list")
            record_index = 0
            has_target = False
            for experiment_index, experiment in enumerate(data["experiment"], start=1):
                if not isinstance(experiment, dict) or not isinstance(experiment.get("composition"), list):
                    raise ValueError("each experiment must contain a composition list")
                for composition_index, composition in enumerate(experiment["composition"], start=1):
                    if not isinstance(composition, dict) or not isinstance(composition.get("thermal_properties"), list):
                        raise ValueError("each composition must contain a thermal_properties list")
                    for thermal_index, thermal in enumerate(composition["thermal_properties"], start=1):
                        if not isinstance(thermal, dict):
                            raise ValueError("each thermal property must be an object")
                        if thermal.get("property") in TARGET_PROPERTIES:
                            try:
                                audited_thermal = _normalized_thermal(thermal)
                                row = _row(path.name, experiment, composition, audited_thermal, config)
                            except (TypeError, ValueError) as error:
                                row = {
                                    "file": path.name, "experiment_id": experiment.get("id", ""),
                                    "composition_id": composition.get("id", ""),
                                    "property": thermal.get("property", ""), "salt_system": experiment.get("name", ""),
                                    "unit": thermal.get("unit", ""), "converted_unit": "",
                                    "temperature_range": thermal.get("temperature_range", ""),
                                    "formula": thermal.get("value", ""), "status": "수정 필요",
                                    "issues": f"input normalization failed: {error}", "sample_values": "",
                                }
                            row.update({
                                "experiment_index": experiment_index,
                                "composition_index": composition_index,
                                "thermal_property_index": thermal_index,
                                "_path": path_key,
                                "_record_index": record_index,
                            })
                            rows.append(row)
                            has_target = True
                        record_index += 1
            if not has_target:
                rows.append({
                    "file": path.name, "experiment_index": "", "composition_index": "", "thermal_property_index": "", "experiment_id": "", "composition_id": "", "property": "",
                    "salt_system": "", "unit": "", "converted_unit": "", "temperature_range": "", "formula": "",
                    "status": "검토 필요", "issues": "no target thermal property", "sample_values": "", "_path": path_key,
                })
        except Exception as error:
            rows.append({
                "file": path.name, "experiment_index": "", "composition_index": "", "thermal_property_index": "", "experiment_id": "", "composition_id": "", "property": "",
                "salt_system": "", "unit": "", "converted_unit": "", "temperature_range": "", "formula": "",
                "status": "제외 후보", "issues": f"JSON structure failed: {error}", "sample_values": "", "_path": path_key,
            })
    review_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["file", "experiment_id", "composition_id", "property", "salt_system", "unit", "converted_unit", "temperature_range", "formula", "status", "issues", "sample_values"]
    with review_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in fields}
            for row in rows if row["status"] != "사용 가능"
        )
    return rows


if __name__ == "__main__":
    results = audit()
    counts = {status: sum(row["status"] == status for row in results) for status in LEVEL}
    print(f"Wrote {len(results)} records to source/review/review.csv: {counts}")
