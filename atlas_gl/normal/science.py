"""Shot-local science models. The same state drives GL, motion tracks and the numeric record."""

from math import asin, cos, degrees, radians, sin, sqrt, tau

import numpy as np
from annotated import Illustration
from network import check, key, number, points
from stage import ease

OPTICAL_CENTER = np.array([540.0, 872.0])
ARM = 356.0
KINDS = ("refraction", "ripples", "illustration")


def bounded(x, lo, hi, label):
    check(number(x) and lo <= x <= hi, f"{label} must be in [{lo}, {hi}]")
    return x


def interface(angle_deg, lower, upper):
    """Unpolarized light from below a plane dielectric interface. Angles from the normal."""
    angle = radians(angle_deg)
    si, ci = sin(angle), cos(angle)
    st = lower / upper * si
    if st >= 1.0:
        transmitted, reflectance = None, 1.0
    else:
        ct = sqrt(1 - st * st)
        rs = (lower * ci - upper * ct) / (lower * ci + upper * ct)
        rp = (lower * ct - upper * ci) / (lower * ct + upper * ci)
        reflectance = 0.5 * (rs**2 + rp**2)
        transmitted = degrees(asin(st))
    return dict(
        incident_deg=angle_deg,
        transmitted_deg=transmitted,
        reflected_fraction=reflectance,
        transmitted_fraction=1.0 - reflectance,
    )


class Refraction:
    def __init__(self, spec, duration):
        check(
            set(spec) == {"kind", "n_lower", "n_upper", "angle_deg"},
            "Specify both indices and angle_deg",
        )
        self.lower, self.upper = [bounded(spec[k], 1, 3, k) for k in ("n_lower", "n_upper")]
        self.keys = points(spec["angle_deg"]).tolist()
        check(
            self.keys[0][0] == 0
            and self.keys[-1][0] <= duration
            and all(b[0] > a[0] for a, b in zip(self.keys, self.keys[1:]))
            and all(0 <= v <= 68 for _, v in self.keys),
            "Order angles from 0 to 68 degrees within shot",
        )
        self.pins = ("interface",)

    def observation(self, t):
        return interface(key(self.keys, t), self.lower, self.upper)

    def sample(self, t, stage):
        state = self.observation(t)
        a = radians(state["incident_deg"])
        incident = np.array([sin(a), -cos(a)])
        b = state["transmitted_deg"]
        through = [0.0, 0.0] if b is None else [sin(radians(b)), -cos(radians(b))]
        if stage:
            stage.field = (
                "refraction",
                dict(
                    origin=OPTICAL_CENTER,
                    arm=(ARM,),
                    seconds=(t,),
                    incoming=incident,
                    outgoing=through,
                    powerR=(state["reflected_fraction"],),
                ),
            )
        return {
            "interface": OPTICAL_CENTER,
            "emitter": OPTICAL_CENTER - ARM * incident,
            "reflected": OPTICAL_CENTER + incident * [265.0, -265.0],
        }


def displacement(r, t, frequency, wavelength, source):
    """Normalized scalar displacement. Match the radial envelope in ripples.glsl."""
    start, phase, reverse = source
    cycles = (t - start) * frequency - r / wavelength
    attack = ease(0.0, 0.65, cycles)
    flip = ease(reverse, reverse + 0.5, cycles)
    return attack * (1 - 2 * flip) * sin(tau * cycles + phase) / sqrt(1 + r / wavelength)


class Ripples:
    def __init__(self, spec, duration):
        check(
            set(spec) == {"kind", "frequency_hz", "wavelength_px", "sources"},
            "Specify ripple drivers",
        )
        self.f = bounded(spec["frequency_hz"], 0.5, 4, "Frequency")
        self.period_px = bounded(spec["wavelength_px"], 84, 360, "Wavelength")
        drivers = spec["sources"]
        check(isinstance(drivers, list) and 1 <= len(drivers) <= 2, "Use one or two sources")
        self.sources = []
        for driver in drivers:
            check(
                isinstance(driver, dict)
                and {"at", "start_s", "phase_deg"}
                <= set(driver)
                <= {"at", "start_s", "phase_deg", "reverse_s"},
                "Specify position, start and phase",
            )
            pos = points([driver["at"]], 1)[0]
            check(
                np.all((pos >= [100, 160]) & (pos <= [980, 1129])),
                "Keep drivers behind the cut plane",
            )
            start = bounded(driver["start_s"], 0, duration, "Start")
            phase = radians(bounded(driver["phase_deg"], -360, 360, "Phase"))
            reverse = 1e4
            if "reverse_s" in driver:
                reverse = (
                    bounded(
                        driver["reverse_s"],
                        start + 0.65 / self.f,
                        duration - 0.5 / self.f,
                        "Polarity change",
                    )
                    - start
                ) * self.f
            self.sources.append((pos, (start, phase, reverse)))
        self.midpoint = np.mean([p for p, _ in self.sources], axis=0)
        self.probe = np.array([self.midpoint[0], 1290.0])
        if len(drivers) == 2:
            check(
                np.linalg.norm(self.sources[0][0] - self.midpoint) >= 80, "Separate ripple drivers"
            )
        self.pins = tuple(f"base{i}" for i in range(len(drivers)))

    def height(self, at, t):
        return sum(
            displacement(float(np.linalg.norm(at - p)), t, self.f, self.period_px, source)
            for p, source in self.sources
        )

    def observation(self, t):
        return dict(
            midpoint_displacement=self.height(self.midpoint, t),
            probe_displacement=self.height(self.probe, t),
            driver_displacements=[
                displacement(0.0, t, self.f, self.period_px, source) for _, source in self.sources
            ],
        )

    def sample(self, t, stage):
        state = self.observation(t)
        probe = self.probe - [0.0, 62.0 * state["probe_displacement"]]
        uniforms = dict(
            seconds=(t,),
            frequency=(self.f,),
            wavelength=(self.period_px,),
            count=(len(self.sources),),
            section=self.probe,
            floatAt=probe,
        )
        tracks = {"probe": probe}
        for i, (p, source) in enumerate(self.sources):
            height = state["driver_displacements"][i]
            uniforms[f"driver{i}"] = (*p, height)
            uniforms[f"control{i}"] = source
            tracks[f"base{i}"] = p
            tracks[f"head{i}"] = p - [0.0, 17.0 * height]
        if stage:
            stage.field = ("ripples", uniforms)
        return tracks


class Shot:
    """Frame samples are independent, including when seeking directly to a later cue."""

    def __init__(self, row, duration):
        check(
            set(row)
            <= {
                "id",
                "scene",
                "frames",
                "cue",
                "source",
                "check",
                "hold",
                "model",
                "camera",
                "no_contact_reason",
                "voice_pacing",
                "fps",
            },
            "Unexpected science field",
        )
        model = row.get("model")
        check(isinstance(model, dict) and model.get("kind") in KINDS, "Choose a science model")
        self.kind = model["kind"]
        factory = dict(refraction=Refraction, ripples=Ripples, illustration=Illustration)
        self.model = factory[self.kind](model, duration)
        self.camera = row.get("camera", [[0, [540, 960, 1]]])
        check(isinstance(self.camera, list) and 0 < len(self.camera) <= 100, "Specify camera keys")
        previous = -1
        for frame in self.camera:
            check(
                isinstance(frame, list)
                and len(frame) == 2
                and number(frame[0])
                and previous < frame[0] <= duration
                and isinstance(frame[1], list)
                and len(frame[1]) == 3
                and all(number(v) for v in frame[1])
                and 0.24 <= frame[1][2] <= 6,
                "Use [time, [x, y, zoom]]",
            )
            previous = frame[0]
        check(self.camera[0][0] == 0, "Start the lens at zero")

    def sample(self, t, stage=None):
        x, y, zoom = [key([(a, v[j]) for a, v in self.camera], t) for j in range(3)]
        center = np.array([x, y])
        if stage:
            stage.camera(center, zoom)
        if self.kind == "illustration":
            return self.model.sample(t, stage, center, zoom)
        tracks = self.model.sample(t, stage)
        for p in tracks.values():
            check(np.all(abs(p - center) * zoom <= [485, 885]), "Keep the experiment in the lens")
        return tracks
