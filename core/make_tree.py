from pathlib import Path


def make_tree(records_by_file, config, filelist):
    tree = {}
    rounding_digits = config.get("composition_rounding_digits", False)
    if rounding_digits is not False and (
        isinstance(rounding_digits, bool)
        or not isinstance(rounding_digits, int)
        or rounding_digits < 0
    ):
        raise ValueError("composition_rounding_digits must be a non-negative integer or false.")

    for file_index, records in enumerate(records_by_file):
        try:
            for record_index, item in enumerate(records, start=1):
                property_name, name, composition_data = item[0]
                composition_unit, composition = composition_data
                correlation = item[1]

                if property_name not in config["properties"]:
                    continue

                if len(composition) != len(config["materials"][name]):
                    raise ValueError("Composition length does not match the salt-system definition.")

                if tree.get(property_name) is None:
                    tree[property_name] = {}
                if composition_unit == "weight percent":
                    x = []
                    for j in range(len(config["materials"][name])):
                        x.append(composition[j] / config["composition"][config["materials"][name][j]])
                    composition = [i / sum(x) for i in x]
                elif composition_unit == "mass fraction":
                    x = []
                    for j in range(len(config["materials"][name])):
                        x.append(composition[j] / config["composition"][config["materials"][name][j]])
                    composition = [i / sum(x) for i in x]

                if rounding_digits is False:
                    composition_key = tuple(composition)
                else:
                    composition_key = tuple(round(value, rounding_digits) for value in composition)
                if tree[property_name].get(name) is None:
                    tree[property_name][name] = {}
                if tree[property_name][name].get(composition_key) is None:
                    tree[property_name][name][composition_key] = []

                entry = correlation.copy()
                entry["selected"] = False
                entry["index"] = f"{file_index + 1}-{record_index}"
                tree[property_name][name][composition_key].append(entry)
        except Exception as e:
            raise ValueError(f"Error processing data at {Path(filelist[file_index]).name}: {e}")
    return tree
