"""Install the animated reading setup on an Atlas Ensemble.

No episode imports. The caller supplies the room layout, timed poses, root
transform, book matrix track, expression tracks and optional performance cues.
"""

from actor_response import Tissue, facial_controls
from boris_model import np
from contact_rig import Props
from reader_detail import Detail, pressure
from reader_suit import Suit
from reading import EDGE, GRIP_Z
from runtime import require


def install_reader(cast, root, tags, *, arm, arm_top, table, arrival=None, body=None, digits=None):
    """Call once after the two pose tracks are evaluated, before VBO allocation."""
    n = len(cast.book)
    require(
        n > 0 and n == len(cast.boris) == len(cast.dad["reading"]), "Inconsistent character clocks"
    )
    arrival = n if arrival is None else arrival
    require(0 <= arrival <= n, "Invalid armrest mark")
    cues = {
        k: np.broadcast_to(np.asarray((body or {}).get(k, 0.0), float), (n,))
        for k in ("inhale", "reach", "recoil")
    }
    cast.muscles = facial_controls(
        cast.eyes, cast.brows, cast.intent, cast.cheeks, getattr(cast, "expression_overrides", None)
    )
    pressure(cast, root, digits or {})
    cast.props = Props(cast, root, tags, arrival, arm, arm_top, EDGE, GRIP_Z)
    cast.floor = np.where(np.arange(n) >= arrival, arm_top, table) - cast.props.foam.cat_depth
    cast.boris[:, :, 1, 3] -= cast.props.foam.cat_depth[:, None]
    cast.tail[:, :, 1, 3] -= cast.props.foam.cat_depth[:, None]
    cast.tissue = Tissue(cast, cast.first_dad, cast.muscles, root)
    cast.suit = Suit(cast, cues)
    cuts = (arrival,) if 0 < arrival < n else ()
    cast.detail = Detail(cast, cuts)


def reader_blocks(actor, i):
    """Contiguous, non-overlapping dynamic VBO blocks for one arbitrary frame."""
    yield from actor.props.frame(i)
    yield from actor.tissue.frame(i)
    for key, block in actor.suit.frame(i).items():
        yield actor.suit.offset[key], block
    yield actor.detail.start, actor.detail.frame(i)
