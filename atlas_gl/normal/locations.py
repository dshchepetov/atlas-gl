"""A shot owns its environment. A character can play anywhere."""

import cabin
import humanoid
import loft
import numpy as np
from network import check, number
from PIL import Image
from stage import ROOT


class Setting:
    def __init__(self, row, channel="studio"):
        self.path = None
        value = row.get("setting", "home" if channel == "home" else "studio")
        if isinstance(value, str):
            check(value in ("studio", "home", "cabin"), "Unknown setting")
            self.kind = value
            return
        check(
            isinstance(value, dict)
            and set(value) in ({"plate"}, {"plate", "scale"})
            and isinstance(value["plate"], str),
            "Set an RGB plate and optional scale",
        )
        path = (ROOT / value["plate"]).resolve()
        check(
            path.is_relative_to(ROOT)
            and path.suffix.lower() in (".png", ".jpg", ".jpeg")
            and path.is_file(),
            "Missing local artwork",
        )
        with Image.open(path) as im:
            check(im.mode == "RGB" and 0 < max(im.size) <= 8192, "Use an RGB plate up to 8192 px")
            self.size = im.size
        self.scale = value.get("scale", 1)
        check(
            number(self.scale) and 0.1 <= self.scale <= 4, "Scale in stage units per source pixel"
        )
        self.kind, self.path = "plate", path

    def frame(self, s, t, lens, *, seated=False, seat_x=None, shared=False):
        x, y, z = lens
        if s:
            s.camera([x, y], z)
        if self.path:
            # The centre of any plate is at the centre of the base stage.
            centre = (np.array([x, y]) - [540, 960]) / self.scale + np.array(self.size) / 2
            span = np.array([540, 960]) / (z * self.scale)
            check(
                np.all(centre - span >= -1.0e-6)
                and np.all(centre + span <= np.array(self.size) + 1.0e-6),
                "Camera leaves setting plate",
            )
            if s:
                s.plate = self, centre, z * self.scale
            return
        if self.kind == "cabin":
            check(seated and seat_x is not None, "Use a seated solo role for the window seat")
            if s:
                cabin.window(s, t, seat_x + 552)
                cabin.seat(s, seat_x)
            return
        if s:
            if self.kind == "home":
                if seated:
                    humanoid.room(s)
                elif shared:
                    loft.draw(s, t, clock=(540, 92), planter=1990)
                else:
                    loft.draw(s, t)
            else:
                s.wash(-1900, -2000, -1900, 5100, 6000, "FFFBEC", "F6E2C8")
