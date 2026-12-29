"""Measured-TCP handover guard. One instance per scene, before pick51.project.

No state from the simulator, apart from the measured end effectors. The
forecast is a tracking heuristic, not a collision certificate. Distances are
metres. Exactly one arm may yield in one five-control packet.
"""
import numpy as np


def tip(x):
    x = np.asarray(x)
    pitch, yaw = x[..., 4], x[..., 5]
    v = np.stack((np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw),
                  -np.sin(pitch)), axis=-1)
    return x[..., :3] + .154*v


def tips(p):
    return tip(np.asarray(p).reshape(-1, 2, 7))


def separation(path):
    """Minimum synchronous distance, including crossings between ticks."""
    rel = path[:, 1] - path[:, 0]
    if len(rel) == 1:
        return float(np.linalg.norm(rel[0]))
    return closest(rel[:-1], rel[1:])


def closest(start, end):
    d = end-start
    t = np.clip(-np.sum(start*d, axis=-1) / np.maximum(np.sum(d*d, axis=-1), 1.e-12), 0., 1.)
    return float(np.min(np.linalg.norm(start+t[..., None]*d, axis=-1)))


def forecast(last, measured, request):
    # A hand can lag the other. Include each arm's own measured-command
    # error and unlike response times for the approach and the transfer.
    path = np.concatenate((last[None], request))
    slow = np.empty_like(path)
    slow[0] = measured
    for i in range(1, len(path)):
        slow[i] = slow[i-1] + .42*(path[i]-slow[i-1])
    fast = path.copy()
    fast[0] = measured
    mixed1, mixed2 = fast.copy(), fast.copy()
    mixed1[:, 0], mixed2[:, 1] = slow[:, 0], slow[:, 1]
    return min(map(separation, (path, slow, fast, mixed1, mixed2)))


def retreat(last, home, step):
    """First lift with no horizontal motion. Then return above the table."""
    if step >= 6:
        return np.tile(home, (5, 1))
    w = np.arange(1., 6.)[:, None]/5.
    if step == 0:
        p = np.tile(last, (5,1))
        p[:, 2] += w[:, 0]*np.clip(-.05-tip(last)[2], 0., .100)
    else:
        u = w/(6-step)
        p = last + u*(home-last)
        delta = (home[3:6]-last[3:6]+np.pi) % (2*np.pi)-np.pi
        p[:, 3:6] = last[3:6]+u*delta
        goal = tip(home)
        goal[2] += .058*min(1., (5-step)/2.)
        p[:, :3] += tip(last) + u*(goal-tip(last)) - tip(p)
        if step == 5:
            p[-1] = home
    p[:, 6] = home[6]
    return p


def overhead(last, hand, other, margin):
    """Lift first; keep the requested XY, angles and finger positions."""
    x, y = tip(hand), tip(other)
    d2 = np.sum((x[:, :2]-y[:, :2])**2, axis=1)
    floor = y[:, 2] + np.sqrt(np.maximum(0., margin**2-d2))
    z = np.where(d2 < margin**2, np.maximum(x[:, 2], floor), x[:, 2])
    for j in range(3, -1, -1):
        z[j] = max(z[j], z[j+1]-.019)
    h = tip(last)[2]
    out = hand.copy()
    for i in range(5):
        h = max(x[i, 2], min(h+.021, max(h-.016, z[i])))
        out[i, 2] += h-x[i, 2]
    return out


def entry(last, hand, phase):
    """Wait five controls, pass outside, then descend to rejoin before close."""
    out = hand.copy()
    if phase == 0:
        out[:, :6] = last[:6]
        return out
    x = tip(hand)
    height = (.012, .012, -.030, -.095)[phase-1]
    out[:, 2] += np.maximum(height-x[:, 2], 0.)
    if phase <= 3:
        out[:, 0] += np.minimum((-.075 if phase<=2 else -.045)-x[:, 0], 0.)
    return out


class Guard61:
    def __init__(self, home):
        self.home = np.asarray(home, float).reshape(2,7).copy()
        self.aborted = {}
        self.routes = set()
        self.back = {}

    def apply(self, q, last, cmd, state, log):
        p = np.asarray(cmd)
        last = np.asarray(last, float)
        measured = np.asarray(state, float)
        x, y, req = tips(last)[0], tips(measured)[0], tips(p)
        lag = float(np.max(np.linalg.norm(x-y, axis=1)))
        pred = forecast(x, y, req)
        radius = .133 + min(.025, .55*lag)
        info = dict(changed=False, arm=None, c=None, mode="none", aborted=False,
                    target_gap_mm=None, min_request_mm=separation(req)*1000.,
                    min_guarded_mm=separation(req)*1000., before=None, preview=None,
                    predicted_mm=pred*1000., measured_mm=float(np.linalg.norm(y[1]-y[0])*1000),
                    tracking_mm=lag*1000., entry=False, offset_mm=0., switched=False)

        def finish(c, a, hand, mode):
            sl = slice(a*7,a*7+7)
            info.update(arm=int(a), c=int(c))
            if np.array_equal(hand, p[:, sl]):
                return p, info
            out = p.copy()
            out[:, sl] = hand
            info.update(changed=True, mode=mode, before=p[:, sl].tolist(),
                        min_guarded_mm=separation(tips(out))*1000.)
            return out, info

        moves = {v["c"]:v for v in log.get("moves", ())}
        act = {v["c"]:v for v in log.get("active", ())}
        retries = {v["c"]:v for v in log.get("retries", ())}
        switch = next((v for v in moves.values() if v.get("switched")), None)
        if switch is not None:
            # The active move owns its requested arm; a stale yellow retry
            # may still appear in the trace while the green move takes over.
            c, a = switch["c"], int(switch["arm"])
            k, total = switch["step"], switch["cost"]
            info.update(switched=True, arm=a, c=int(c))
            if 5*k >= total:
                return p, info
            sl, op = slice(7*a, 7*a+7), slice(7*(1-a), 7*(1-a)+7)
            if (k<8 or k*5>=total-20) and pred<radius and last[7*a+6]>=3.5:
                return finish(c,a,overhead(last[sl],p[:,sl],p[:,op],radius),"switch_raise")
            return p, info

        c = 0 if q < 60 else 1
        phase = q - (32 + 28*c)
        if phase < -4 or phase > 32:
            return p, info
        a = int(moves.get(c, {}).get("arm", 1-c))
        b = 1-a
        sl, op = slice(7*a,7*a+7), slice(7*b,7*b+7)
        first, second = act.get(c,{}), act.get(c+1,{})
        r = retries.get(c)
        if r is not None and r["k"] >= 4 + sum(r["windows"])//5:
            return p, info
        if r is None:
            # Extra clearance only during the *released* wrist's existing
            # rise. Retain the original 50-step rise and return schedule.
            if (first.get("stage") in ("clear","retreat") and 11<=phase<20
                    and c not in moves and last[sl][6]>=3.5 and measured[sl][6]>=3.2
                    and pred < radius):
                return finish(c,a,overhead(last[sl],p[:,sl],p[:,op],radius),"clear")
            return p, info

        k = r["k"]
        earlier = r.get("target")
        incoming = second.get("pick")
        if earlier and incoming is not None and c+1 not in moves:
            pos = np.asarray(earlier["tip"])[:2]
            aim = np.asarray(incoming)[:2]
            d = float(np.linalg.norm(pos-aim))
            info["target_gap_mm"] = 1000.*d
            approach = {70:20,65:15,55:10}.get(r["windows"][0],15)
            ready = second.get("stage") in ("approach","descend","align")
            if (d<.112 and ready and 5*(k-4)<approach+10 and
                    last[sl][6]>=3.5 and measured[sl][6]>=3.2):
                self.aborted.setdefault(c,q)
            # Check shared workspace from current measured positions toward
            # camera targets; the route does not require future commands.
            sweep = min(closest(y[a,:2]-y[b,:2], pos-aim),
                        closest(y[a,:2]-y[b,:2], pos-y[b,:2]),
                        closest(pos-y[b,:2], pos-aim))
            info["crossing_mm"] = sweep*1000.
            if (phase==0 and ready and 4<=k<=9 and d>=.112 and
                    min(pred,sweep)<radius+.025 and last[op][6]>=3.5):
                self.routes.add(c)
        if c in self.aborted:
            info.update(aborted=True, abort_q=int(self.aborted[c]))
            hand = retreat(last[sl],self.home[a],q-self.aborted[c])
            return finish(c,a,overhead(last[sl],hand,p[:,op],radius),"retreat")
        info["entry"] = c in self.routes
        if c in self.routes and 0<=phase<=4 and c+1 not in moves:
            return finish(c+1,b,entry(last[op],p[:,op],phase),"outside")
        if 15<=phase<=22 and c+1 not in moves:
            # Residual separation after the incoming hand has closed.
            # The next carry starts from the last issued tip, unlike the
            # fixed-request offline replay. Don't add an offset to it again.
            goal = first.get("goal")
            crossing = (closest(y[a,:2]-y[b,:2], np.asarray(goal)[:2]-y[b,:2])
                        if goal is not None else pred)
            if phase==15 and c in self.routes and (crossing<radius+.050 or pred<.245):
                self.back[c] = x[b,0]
            if c in self.back:
                t = (phase-15)*5+np.arange(1.,6.)
                s = np.clip(t/12.,0.,1.)
                dx = .021*(1.-np.cos(np.pi*s))
                hand = p[:,op].copy()
                # From check onward the Actor can inherit the displacement.
                # Bound the total excursion from the start of this lift.
                step = np.minimum(dx, np.maximum(0.,req[:,b,0] - self.back[c] + dx))
                hand[:,0] -= step
                info["offset_mm"] = float(1000.*np.max(step))
                return finish(c+1,b,hand,"back")
        if pred<radius:
            hand = overhead(last[sl],p[:,sl],p[:,op],radius)
            return finish(c,a,hand,"raise")
        return p, info
