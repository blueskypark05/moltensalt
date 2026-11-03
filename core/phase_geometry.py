import math


def normalize_composition(composition):
    """Normalize composition values so that their sum is one."""
    total = sum(composition)
    if total <= 0:
        raise ValueError("Composition total must be positive.")
    return tuple(value / total for value in composition)


def composition_to_xy(composition):
    composition = normalize_composition(composition)
    return composition[1] + composition[2] / 2, composition[2] * math.sqrt(3) / 2


def convex_hull(points):
    points = sorted(set(points))
    if len(points) <= 1:
        return points

    def cross(origin, point_a, point_b):
        return (
            (point_a[0] - origin[0]) * (point_b[1] - origin[1])
            - (point_a[1] - origin[1]) * (point_b[0] - origin[0])
        )

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return lower[:-1] + upper[:-1]


def is_inside_hull(point, hull, tolerance=1e-9):
    if not hull:
        return False
    if len(hull) == 1:
        return math.dist(point, hull[0]) <= tolerance
    if len(hull) == 2:
        return is_on_segment(point, hull[0], hull[1], tolerance)

    inside = False
    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        if is_on_segment(point, start, end, tolerance):
            return True

        if (start[1] > point[1]) != (end[1] > point[1]):
            intersection_x = (
                (end[0] - start[0]) * (point[1] - start[1])
                / (end[1] - start[1])
                + start[0]
            )
            if point[0] < intersection_x:
                inside = not inside
    return inside


def is_on_segment(point, start, end, tolerance):
    cross_product = (
        (point[0] - start[0]) * (end[1] - start[1])
        - (point[1] - start[1]) * (end[0] - start[0])
    )
    if abs(cross_product) > tolerance:
        return False

    return (
        min(start[0], end[0]) - tolerance <= point[0] <= max(start[0], end[0]) + tolerance
        and min(start[1], end[1]) - tolerance <= point[1] <= max(start[1], end[1]) + tolerance
    )
