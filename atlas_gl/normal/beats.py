"""Director-level poses. Each row is an editable ensemble, with optional timed accents."""

# Screen left hand, screen right hand, facial expression, head, eyes, body
POSES = {
    "at_ease": ("relax", "rest", "neutral", "front", "center", "casual"),
    "on_sofa": ("lap", "lap", "smile", "front", "center", "easy"),
    "hello": ("hip", "wave", "grin", "tilt_left", "center", "right"),
    "come_on": ("offer", "offer", "pleading", "up", "center", "easy"),
    "listen": ("listen", "hip", "curious", "tilt_left", "left", "left"),
    "plug_ears": ("ear", "ear", "relief", "front", "center", "easy"),
    "start_thinking": ("hip", "chin", "thinking", "tilt_right", "up_left", "right"),
    "remember": ("temple", "hip", "curious", "front", "up_right", "left"),
    "aha": ("hip", "point_up", "delighted", "up", "up_right", "proud"),
    "not_sure": ("shrug", "shrug", "confused", "tilt_right", "center", "shrug"),
    "seriously": ("hip", "hip", "skeptical", "doubt", "left", "left"),
    "really": ("heart", "what", "startled", "recoil", "center", "recoil"),
    "look_here": ("hip", "point_out", "curious", "right", "right", "right"),
    "over_there": ("point_out", "hip", "smile", "left", "left", "left"),
    "explain": ("one", "explain", "smile", "front", "center", "easy"),
    "just_a_bit": ("tiny", "hip", "skeptical", "left", "left", "left"),
    "wait": ("stop", "one", "worried", "front", "center", "alert"),
    "shh": ("hip", "hush", "whistle", "front", "left", "easy"),
    "yawn": ("belly", "gasp", "yawn", "up", "down", "slouch"),
    "stomach": ("belly", "chest", "worried", "down", "down", "bow"),
    "nose_tickles": ("nose", "one", "wince", "front", "down_left", "alert"),
    "embarrassed": ("hide", "belly", "embarrassed", "shy", "down_right", "slouch"),
    "who_me": ("chest", "point_in", "confused", "recoil", "center", "easy"),
    "brace": ("guard", "guard", "determined", "down", "center", "brace"),
    "scared": ("recoil", "recoil", "panic", "recoil", "right", "recoil"),
    "gasp": ("chest", "gasp", "gasp", "tilt_left", "right", "alert"),
    "phew": ("heart", "hip", "relief", "up", "center", "easy"),
    "nailed_it": ("hip", "thumbs_up", "smirk", "tilt_left", "center", "proud"),
    "victory": ("cheer", "high_five", "delighted", "up", "up_right", "proud"),
    "nope": ("stop", "hip", "deadpan", "front", "center", "easy"),
    "all_good": ("thumbs_up", "okay", "grin", "front", "center", "easy"),
    "funny": ("belly", "belly", "laugh", "up", "center", "slouch"),
    "bye": ("wave", "hip", "smile", "tilt_right", "center", "left"),
}
CHANNELS = ("left", "right", "face", "head", "gaze", "body")


def expand(beats, tracks):
    """Pose names are arrival times. A directed track can replace one whole channel."""
    if not isinstance(beats, list) or len(beats) > 500:
        raise ValueError("Use a list of [second, pose] pairs")
    if not beats:
        return tracks
    result = {name: [] for name in CHANNELS}
    for cue in beats:
        if not (
            isinstance(cue, list) and len(cue) == 2 and isinstance(cue[1], str) and cue[1] in POSES
        ):
            raise ValueError("Unknown acting beat")
        for name, value in zip(CHANNELS, POSES[cue[1]], strict=True):
            result[name].append([cue[0], value])
    return {**result, **tracks}
