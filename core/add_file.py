import json
from pathlib import Path
from core.input_schema import _normalized_thermal, _record_metadata

def AddFile(file_path, config):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to add file: {file_path}\n\n{e}")
    try:
        data_info = [data["source"], data["url"]]
        data_export = []
        info_str = []
        record_index = 0
        for experiment_index, material_dict in enumerate(data["experiment"], start=1):
            source_name = material_dict["name"]
            alias = config.get("material_aliases", {}).get(source_name, {})
            name = alias.get("canonical", source_name)
            zero_components = set(alias.get("zero_components", []))
            info_list = []
            for composition_index, composition_dict in enumerate(material_dict["composition"], start=1):
                composition = [composition_dict["unit"],[]]
                for material in config["materials"][name]:
                    if material in composition_dict:
                        composition[1].append(composition_dict[material])
                    elif material in zero_components:
                        composition[1].append(0)
                    else:
                        raise KeyError(material)
                for thermal_index, thermal_dict in enumerate(composition_dict["thermal_properties"], start=1):
                    current_index = record_index
                    record_index += 1
                    if thermal_dict.get("property") not in config["properties"]:
                        continue
                    try:
                        normalized = _normalized_thermal(thermal_dict)
                        metadata = _record_metadata(Path(file_path), data, material_dict,
                                                    composition_dict, normalized, normalized.get("quality"),
                                                    experiment_index, composition_index, thermal_index)
                    except (KeyError, TypeError, ValueError):
                        continue
                    info_list.append(normalized["property"])
                    data_export.append([[normalized["property"], name, composition], {
                        "source": data["source"], "correlation": normalized["value"],
                        "unit": normalized["unit"], "temperature_range": normalized["temperature_range"],
                        "weight": normalized.get("weight", 100), "_source_record_index": current_index,
                        **metadata}])
            info_str.append(source_name + " - " + ", ".join(info_list))
        data_info.append(", ".join(info_str))

    except KeyError as e:
        raise ValueError(f"Missing required key in file: {file_path}\n\n{e}")
    except Exception as e:
        raise ValueError(f"Unexpected error occurred while processing file: {file_path}\n\n{e}")
    return data_info, data_export
