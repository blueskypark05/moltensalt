from property_api import correlation


def print_result(label, result):
    T = result["T"]
    V = result["value"]
    u = result["uncertainty"]

    print(label)
    print("T [K]:", T)
    print("value:", V)
    print("uncertainty:", u)
    print("unit:", result["unit"])
    print("uncertainty_status:", result["uncertainty_status"])
    print()


def main():
    case_file = None
    source = correlation(case_file)

    density = source.property("density", "FLiBe", 0.66, T=[800, 850, 900])
    print_result("FLiBe density (LiF 0.66, BeF2 0.34)", density)

    conductivity = source.property(
        "thermal conductivity", "FLiNaK", (0.465, 0.115), step=25
    )
    print_result(
        "FLiNaK thermal conductivity (LiF 0.465, NaF 0.115, KF 0.42)",
        conductivity,
    )


if __name__ == "__main__":
    main()
