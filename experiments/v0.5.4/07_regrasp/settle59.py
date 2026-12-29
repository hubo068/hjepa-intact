"""Historical late green loss only. Allocate more time for settling, never in the main panel."""
import numpy as np
from moves43 import pose
from sort04 import interpolate
from retryplus59 import Retry, windows

MODES = ("early", "shallow", "aligned", "parallel")


def trajectory(motion, goal, home, u, mode):
    # Do not retime an early or very late trigger. Only the 25-step transfer.
    assert mode in MODES
    pickup, carry, back = windows(u)
    if carry != 25:
        return motion, (pickup, carry, back)
    flat = motion.reshape(-1, 7).copy()
    # The last ten lift commands are holds. Start the horizontal motion
    # during the final ten, leaving 15 additional controls before release.
    first = pickup - 10
    start = flat[first - 1].copy()
    assert np.allclose(start, flat[first:pickup])
    keep = mode in ("aligned", "parallel")
    shallow = mode in ("shallow", "parallel")
    pitch, yaw = np.rad2deg(start[4:6]) if keep else (65., 0.)
    mid = pose(goal, -.163 if shallow else -.185, start[6], pitch, yaw)
    opening = mid.copy()
    opening[6] = 4.5
    clear = opening.copy()
    clear[2] += .055
    b = back + 10
    flat[first:] = np.vstack([
        interpolate(start, mid, 25), np.tile(mid, (3, 1)),
        interpolate(mid, opening, 5), np.tile(opening, (3, 1)),
        interpolate(opening, clear, 7), interpolate(clear, home, b-18)])
    # Keep the pickup scoring window fixed. Also report full 25-step
    # transfer continuity and final drift, independent of the segment split.
    return flat.reshape(-1, 5, 7), (pickup, 15, b)


def variant(mode):
    class Earlier(Retry):
        def act(self, q, history, last):
            cmd, meta = super().act(q, history, last)
            if meta['k'] == 4 and self.target is not None:
                self.motion, self.lengths = trajectory(self.motion, self.goal, self.home, self.u, mode)
            meta['release'] = mode
            meta['windows'] = getattr(self, 'lengths', windows(self.u))
            return cmd, meta
    return Earlier
