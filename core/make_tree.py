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
            for record_index, record in enumerate(records, start=1):
                property_name, material_name, composition_data = record[0]
                composition_unit, composition = composition_data
                correlation_data = record[1]

                if property_name not in config["properties"]:
                    continue

                if len(composition) != len(config["materials"][material_name]):
                    raise ValueError("Composition length does not match the salt-system definition.")

                if tree.get(property_name) is None:
                    tree[property_name] = {}
                if composition_unit == "weight percent":
                    x = []
                    mole_amounts = []
                    for j in range(len(config["materials"][material_name])):
                        mole_amounts.append(composition[j] / config["composition"][config["materials"][material_name][j]])
                    composition = [amount / sum(mole_amounts) for amount in mole_amounts]
                elif composition_unit == "mass fraction":
                    mole_amounts = []
                    for j in range(len(config["materials"][material_name])):
                        mole_amounts.append(composition[j] / config["composition"][config["materials"][material_name][j]])
                    composition = [amount / sum(mole_amounts) for amount in mole_amounts]

                composition_key = tuple(composition)
                if rounding_digits is False:
                    rounded_composition = composition_key
                else:
                    rounded_composition = tuple(round(value, rounding_digits) for value in composition)
                if tree[property_name].get(material_name) is None:
                    tree[property_name][material_name] = {}
                if tree[property_name][material_name].get(composition_key) is None:
                    tree[property_name][material_name][composition_key] = []

                entry = correlation_data.copy()
                entry["composition_rounded"] = rounded_composition
                entry["selected"] = False
                entry["index"] = f"{file_index + 1}-{record_index}"
                tree[property_name][material_name][composition_key].append(entry)
        except Exception as e:
            raise ValueError(f"Error processing data at {Path(filelist[file_index]).name}: {e}")
    return tree
