"""Compare the interior of five world-frame commands with a shared geometric endpoint.

The planner owns all orientations and the fifth command. Only the INTACT branch
reads the three RGB images. This is a simulation experiment, not a robot driver.
"""
from time import perf_counter
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

XYZ = [0, 1, 2, 7, 8, 9]
RPY = [3, 4, 5, 10, 11, 12]
JAW = [6, 13]
DIMS = XYZ + JAW
H_OPEN = 5.717175
TRAIN_CLOSED = 4.5
TAU = np.arange(1, 6)[:, None] / 5.
# Metres for XYZ, H gripper command radians for the last two dimensions.
CORRIDOR = np.array([.002]*6 + [.08]*2)
SPEED = np.array([.021]*6 + [.96]*2)
ACCEL = np.array([.017]*6 + [.90]*2)
# Four unknown residuals between fixed zero residuals at step 0 and step 5.
_D2 = np.diff(np.eye(6), n=2, axis=0)[:, 1:-1]
_SMOOTH = np.linalg.inv(np.eye(4) + 3. * _D2.T @ _D2)


def _model_input(state, home):
    """Same initial-relative pose and provisional H jaw map as official04."""
    rel = np.asarray(state, dtype=float).copy()
    rel[XYZ] -= home[XYZ]
    current = Rotation.from_euler('xyz', rel[RPY].reshape(2, 3))
    initial = Rotation.from_euler('xyz', home[RPY].reshape(2, 3))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Gimbal lock detected.*')
        rel[RPY] = (current * initial.inv()).as_euler('xyz').ravel()
    rel[JAW] = TRAIN_CLOSED * np.clip(1. - rel[JAW]/H_OPEN, 0., 1.)
    return rel.astype(np.float32)


def _world_dims(pred, home):
    """Decode only the eight learned coordinates used for command generation."""
    cmd = np.asarray(pred, dtype=float)[:, DIMS].copy()
    cmd[:, :6] += home[XYZ]
    cmd[:, 6:] = H_OPEN * np.clip(1. - cmd[:, 6:]/TRAIN_CLOSED, 0., 1.)
    return cmd


def _predict(live, images, state, home, end):
    """Follow refine04's five damped latent updates with the geometric subgoal."""
    import torch
    raw = live.step(images, _model_input(state, home))
    with torch.inference_mode(False), torch.enable_grad():
        z, history, initial = [v.detach().float().clone() for v in live.latest]
        target = torch.as_tensor(_model_input(end, home), device=z.device)
        goal = ((target - live.am) / live.std)[DIMS]
        eye = torch.eye(len(DIMS), device=z.device)
        ctrl = live.model.control
        delta = initial.clone()
        for _ in range(5):
            delta = delta.detach().requires_grad_()
            y = ctrl.direct(z, z + delta, history)[0, -1, DIMS]
            jac = torch.autograd.grad(y, delta, grad_outputs=eye, is_grads_batched=True)[0][:, 0]
            step = jac.T @ torch.linalg.solve(jac @ jac.T + .0001 * eye, goal - y.detach())
            delta = delta.detach() + step * (12. / step.norm().clamp_min(1e-6)).clamp(max=1.)
        with torch.no_grad():
            pred = ctrl.direct(z, z + delta, history)[0] * live.std + live.am
            pred = pred.cpu().numpy()
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite INTACT prediction')
    raw_xyz = _world_dims(raw, home)[-1, :6]
    actor = _world_dims(pred, home)
    return actor, dict(
        actor_xyz_jaw=actor.tolist(), latent_shift=float((delta-initial).norm()),
        raw_end_axis_mae_mm=float(np.abs(raw_xyz-end[XYZ]).mean()*1000),
        refined_end_axis_mae_mm=float(np.abs(actor[-1, :6]-end[XYZ]).mean()*1000))


def _ratio(base, change, bound):
    # Maximal component-wise shrinkage factor inside the speed/accel envelope.
    # If a planner chord already exceeds the limit, never increase the excess.
    margin = np.maximum(bound, np.abs(base)) - np.sign(change)*base
    return np.clip(np.min(margin / np.maximum(np.abs(change), 1e-15), axis=0), 0., 1.)


def shape_block(start, velocity, line, actor):
    """Smooth all four actor residuals jointly, then bound the learned correction.

    The shared endpoint and every stationary coordinate stay exact. Replacing the
    actor's four intermediate predictions with the chord gives the chord exactly.
    Inputs have eight coordinates, in XYZ-left, XYZ-right, grip-left, grip-right order.
    """
    direction = line[-1] - start
    width = np.minimum(.095 * np.abs(direction), CORRIDOR)
    err = actor[:4] - line[:4]
    smooth = _SMOOTH @ np.clip(err, -3.*width, 3.*width)
    residual = np.zeros_like(line)
    residual[:4] = np.clip(smooth, -width, width)
    dv = np.diff(residual, axis=0, prepend=np.zeros((1, 8)))
    v = np.diff(line, axis=0, prepend=start[None])
    da = np.diff(dv, axis=0, prepend=np.zeros((1, 8)))
    a = np.diff(v, axis=0, prepend=velocity[None])
    alpha = np.minimum(_ratio(v, dv, SPEED), _ratio(a, da, ACCEL))
    return line + residual * alpha


def _xyz_max(diff):
    return float(np.linalg.norm(diff[:, :6].reshape(-1, 3), axis=1).max() * 1000.)


class Transformer:
    def __init__(self, method):
        if method not in ('geometry', 'endpoint', 'intact'):
            raise ValueError(method)
        self.method = method
        self.live = None
        if method == 'intact':
            from serve04 import Live04, FIT
            self.live = Live04(FIT)
            self.live.model.requires_grad_(False)
            self.live.goal.requires_grad_(False)
        self.reset()

    def reset(self):
        if self.live is not None:
            self.live.reset()
        self.home = None
        self.prev = None
        self.velocity = np.zeros(8)

    def step(self, images, state, reference):
        t = perf_counter()
        state = np.asarray(state, dtype=float)
        cmd = np.array(reference, dtype=float, copy=True)
        if state.shape != (14,) or cmd.shape != (5, 14):
            raise ValueError('Expected measured 14-vector and 5x14 geometric command')
        if not np.isfinite(state).all() or not np.isfinite(cmd).all():
            raise ValueError('Nonfinite state or reference')
        if cmd[:, JAW].min() < -1e-5 or cmd[:, JAW].max() > H_OPEN+1e-5:
            raise ValueError('Reference gripper outside H command range')
        if self.home is None:
            self.home = state.copy()
            self.prev = state[DIMS].copy()
            self.prev[6:] = np.clip(self.prev[6:], 0., H_OPEN)
        start = self.prev
        baseline = cmd[:, DIMS].copy()
        line = start + TAU * (baseline[-1] - start)
        line[-1] = baseline[-1]
        info = dict(method=self.method)
        if self.method == 'endpoint':
            cmd[:, DIMS] = line
        elif self.method == 'intact':
            actor, detail = _predict(self.live, images, state, self.home, cmd[-1])
            info.update(detail)
            cmd[:, DIMS] = shape_block(start, self.velocity, line, actor)
        sent = cmd[:, DIMS]
        if not np.isfinite(cmd).all() or not np.array_equal(sent[-1], baseline[-1]):
            raise RuntimeError('Invalid transformed command')
        v = np.diff(sent, axis=0, prepend=start[None])
        a = np.diff(v, axis=0, prepend=self.velocity[None])
        change = sent - line
        if self.method == 'intact':
            if np.any(abs(change) > CORRIDOR + 1e-9) or np.any(v*(sent[-1]-start) < -1e-10):
                raise RuntimeError('Correction escaped interpolation corridor')
        self.prev = sent[-1].copy()
        self.velocity = v[-1].copy()
        info.update(
            vs_endpoint_mm=_xyz_max(change),
            vs_endpoint_axis_mm=float(abs(change[:, :6]).max()*1000),
            vs_endpoint_grip=float(abs(change[:, 6:]).max()),
            vs_geometry_mm=_xyz_max(sent-baseline),
            xyz_step_axis_mm=float(abs(v[:, :6]).max()*1000),
            xyz_second_diff_axis_mm=float(abs(a[:, :6]).max()*1000),
            transform_ms=1000.*(perf_counter()-t))
        return cmd, info
