"""How names, fronts and moving subjects are staged on an overview map."""

import math


def region_label(layer):
    """Names that span an area follow a gentle arc. Towns, dates and captions stay straight."""
    return layer["kind"] == "label" and layer.get("role") in ("territory", "sea", "region")


def bend(layer):
    """Signed rise of the arc divided by its length."""
    if not region_label(layer):
        return 0.0
    value = layer.get("curve", 0.065)
    if type(value) not in (int, float) or not 0.025 <= abs(value) <= 0.14:
        raise ValueError("Atlas: the curve of an area name lies between .025 and .14")
    return value


def tilt(layer):
    angle = layer.get("angle", 0)
    if type(angle) not in (int, float) or not -50 <= angle <= 50:
        raise ValueError("Atlas: the angle of an area name lies between -50 and 50 degrees")
    return math.radians(angle)


def emphasis(layer):
    """The rest of the map dims a little while one of these is on screen."""
    if layer["kind"] == "city":
        return bool(layer.get("focus") or "capture" in layer)
    return layer["kind"] == "route" and bool(
        layer.get("asset") or layer.get("focus") or "break" in layer
    )
