"""Revision B. Recover an obscured sheet using its visible row in front RGB."""
import numpy as np
from hl_policy import Rule as Initial, detect, locate


def row_evidence(rgb):
    """Re-segment only a missing paper. Keep the original pixel coordinate frame."""
    observation = detect(rgb)
    reliable = observation[:, 1, 2] >= .65
    if reliable.sum() != 2:
        return observation
    y = observation[reliable, 1, 1]
    if np.ptp(y) > .032:
        return observation
    # A same-coloured block can join the paper contour below the row.
    crop = rgb.copy()
    crop[np.abs(np.arange(len(rgb))/len(rgb)-np.mean(y)) > .091] = 0
    candidate = detect(crop)
    missing = int(np.flatnonzero(~reliable)[0])
    x0, y0, score = candidate[missing, 1]
    if (score >= .65 and abs(y0-y.mean()) < .025 and
            np.min(abs(observation[reliable,1,0]-x0)) > .14):
        observation[missing,1] = candidate[missing,1]
    return observation


class Rule(Initial):
    def __init__(self, home):
        super().__init__(home)
        self.early = []

    def tune(self, arm, pick, paper):
        # Prefer a nearer point on wide paper to a wrist pose outside easy reach.
        # Same radial constraint on both sides, regardless of colour.
        xy, dst, pitch, yaw, depth, pinch = super().tune(arm,pick,paper)
        side = -.52518 if arm else .00682
        room = np.sqrt(max(0., .572**2 - (dst[0]+.32165)**2))
        delta = dst[1]-side
        dst[1] -= np.sign(delta)*np.clip(abs(delta)-room,0.,.069)
        return xy, dst, pitch, yaw, depth, pinch

    def step(self,q,front,state,last):
        if 2 <= q <= 4:
            self.early.append(row_evidence(front))
        return super().step(q,front,state,last)

    def find(self,c):
        block, paper = super().find(c)
        if paper is None:
            paper = locate(self.early,c,1)
        return block, paper
