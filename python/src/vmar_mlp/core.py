"""ctypes adapter: numerical calculations remain in the vMAR.MLP/vMAR C23 libraries."""
from __future__ import annotations

import ctypes as c
import ctypes.util
import math
import os

ACTIVATIONS = {"tanh": 1, "sigmoid": 2, "identity": 3, "softplus": 4,
               "relu": 5, "leaky_relu": 6}
METHODS = {"euler": 1, "rk4": 2}
MODES = {"baseline": 1, "observe": 2, "coupled": 3, "controlled": 4}
_D = c.POINTER(c.c_double)
_S = c.POINTER(c.c_size_t)


def _bind(lib, name, args, result):
    f = getattr(lib, name)
    f.argtypes = args
    f.restype = result
    return f


def _check(status):
    if status != 0:
        raise ValueError(f"Native vMAR.MLP failed with vmar_status={status}")


def _vec(values, width=None, name="vector"):
    try:
        x = tuple(float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite vector") from exc
    if (width is not None and len(x) != width) or not x or not all(map(math.isfinite, x)):
        raise ValueError(f"{name}: invalid size or nonfinite value")
    return x


def _batch(rows, targets, ni, no):
    rows = list(rows)
    targets = list(targets)
    if not rows or len(rows) != len(targets):
        raise ValueError("x and targets must have equal nonzero sample count")
    x = tuple(v for row in rows for v in _vec(row, ni, "x"))
    y = tuple(v for row in targets for v in _vec(row, no, "target"))
    return (c.c_double * len(x))(*x), (c.c_double * len(y))(*y), len(rows)


class _Policy(c.Structure):
    _fields_ = [("initial_step", c.c_double), ("reduction", c.c_double),
                ("max_attempts", c.c_size_t), ("loss_tolerance", c.c_double),
                ("memory_threshold", c.c_double)]


class _Dynamics(c.Structure):
    _fields_ = [("mode", c.c_int), ("eta", c.c_double),
                ("tau", c.c_double), ("coupling", c.c_double), ("control", _Policy)]


class _Observation(c.Structure):
    _fields_ = [("accepted", c.c_int), ("attempts", c.c_size_t),
                ("rejected", c.c_size_t), ("field_evaluations", c.c_size_t),
                ("time_before", c.c_double), ("time_after", c.c_double),
                ("requested_step", c.c_double), ("effective_step", c.c_double),
                ("loss_before", c.c_double), ("loss_after", c.c_double),
                ("gradient_norm_before", c.c_double),
                ("memory_norm_before", c.c_double),
                ("coupling_term_norm_before", c.c_double)]


class _TrainingConfig(c.Structure):
    _fields_ = [("integrator", c.c_int), ("dynamics", _Dynamics),
                ("initial_memory", c.c_double), ("initial_time", c.c_double),
                ("target_time", c.c_double), ("nominal_step", c.c_double),
                ("max_proposals", c.c_size_t)]


class _TracePoint(c.Structure):
    _fields_ = [("proposal_id", c.c_size_t), ("time", c.c_double),
                ("loss", c.c_double), ("gradient_norm", c.c_double),
                ("memory_norm", c.c_double), ("coupling_norm", c.c_double),
                ("effective_step", c.c_double), ("accepted", c.c_int),
                ("rejected", c.c_size_t), ("field_evaluations", c.c_size_t)]


class _TrainingResult(c.Structure):
    _fields_ = [("status", c.c_int), ("parameter_count", c.c_size_t),
                ("memory", _D), ("final_time", c.c_double),
                ("accepted", c.c_size_t), ("rejected", c.c_size_t),
                ("attempts", c.c_size_t), ("field_evaluations", c.c_size_t),
                ("initial_loss", c.c_double), ("final_loss", c.c_double),
                ("trace_count", c.c_size_t), ("trace", c.POINTER(_TracePoint))]


def _dyn(mode, eta, tau, coupling, reduction, attempts, tol, memory_threshold):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {tuple(MODES)}")
    return _Dynamics(MODES[mode], eta, tau, coupling,
                     _Policy(0., reduction, attempts, tol, memory_threshold))


class NativeLibrary:
    """Load libvmar_mlp.so/.dylib explicitly; backend stays in native C23."""

    def __init__(self, path=None):
        path = path or os.environ.get("VMAR_MLP_LIBRARY") or c.util.find_library("vmar_mlp")
        if not path:
            raise FileNotFoundError("Set VMAR_MLP_LIBRARY to libvmar_mlp.so or .dylib")
        self.path = os.fspath(path)
        lib = self.lib = c.CDLL(self.path)
        self.create = _bind(lib, "vmar_mlp_create", [_S, c.c_size_t, c.POINTER(c.c_int), c.c_uint64], c.c_void_p)
        self.free = _bind(lib, "vmar_mlp_free", [c.c_void_p], None)
        self.count = _bind(lib, "vmar_mlp_parameter_count", [c.c_void_p], c.c_size_t)
        self.nin = _bind(lib, "vmar_mlp_input_width", [c.c_void_p], c.c_size_t)
        self.nout = _bind(lib, "vmar_mlp_output_width", [c.c_void_p], c.c_size_t)
        self.params = _bind(lib, "vmar_mlp_parameters", [c.c_void_p], _D)
        self.predict = _bind(lib, "vmar_mlp_predict", [c.c_void_p, _D, _D], c.c_int)
        self.gradient = _bind(lib, "vmar_mlp_loss_gradient", [c.c_void_p, _D, _D, c.c_size_t,
                                                                _D, _D], c.c_int)
        self.step = _bind(lib, "vmar_mlp_step", [c.c_void_p, _D, _D, c.c_size_t,
                                                 c.c_int, c.c_double, c.c_double, c.c_double], c.c_int)
        self.dynamic = _bind(lib, "vmar_mlp_dynamic_step", [c.c_void_p, _D, _D, c.c_size_t,
                         c.c_int, c.POINTER(_Dynamics), c.c_double, _D, c.c_size_t,
                         c.POINTER(c.c_double), c.POINTER(c.c_size_t), c.POINTER(_Observation)], c.c_int)
        self.train = _bind(lib, "vmar_mlp_train", [c.c_void_p, _D, _D, c.c_size_t,
                           c.POINTER(_TrainingConfig), c.POINTER(c.POINTER(_TrainingResult))], c.c_int)
        self.train_free = _bind(lib, "vmar_mlp_training_result_free", [c.POINTER(_TrainingResult)], None)
        self.actions = _bind(lib, "vmar_mlp_evaluate_actions", [c.c_void_p, _D, c.c_size_t,
                             _D, c.c_size_t, c.c_size_t, c.POINTER(c.c_ubyte), _D, _S], c.c_int)
        self.windows = _bind(lib, "vmar_mlp_temporal_windows", [_D, c.c_size_t,
                             c.c_size_t, c.c_size_t, c.c_size_t, _D, _D], c.c_int)


class Network:
    """Own a C23 network; operations require a non-closed instance."""

    def __init__(self, native, widths, activations=None, seed=17):
        self.native = native
        self.widths = tuple(int(w) for w in widths)
        if len(self.widths) < 2 or any(w <= 0 for w in self.widths):
            raise ValueError("At least input and output widths >0 required")
        acts = activations or ["tanh"] * (len(self.widths) - 2) + ["identity"]
        if len(acts) != len(self.widths) - 1 or any(a not in ACTIVATIONS for a in acts):
            raise ValueError("Provide one supported activation per layer")
        w = (c.c_size_t * len(self.widths))(*self.widths)
        a = (c.c_int * len(acts))(*(ACTIVATIONS[x] for x in acts))
        self._ptr = native.create(w, len(w), a, int(seed))
        if not self._ptr:
            raise ValueError("Native network creation failed")
        self._memory = (c.c_double * self.parameter_count)()
        self._time, self._steps = c.c_double(0.), c.c_size_t(0)

    def _live(self):
        if not self._ptr:
            raise RuntimeError("Network is closed")
        return self._ptr

    def close(self):
        if self._ptr:
            self.native.free(self._ptr)
            self._ptr = None

    def __del__(self):
        if getattr(self, "_ptr", None):
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def parameter_count(self):
        return self.native.count(self._live())

    @property
    def parameters(self):
        p = self.native.params(self._live())
        return tuple(p[i] for i in range(self.parameter_count))

    @parameters.setter
    def parameters(self, values):
        x = _vec(values, self.parameter_count, "parameters")
        p = self.native.params(self._live())
        for i, v in enumerate(x):
            p[i] = v

    @property
    def memory(self):
        return tuple(self._memory)

    def predict(self, x):
        x = _vec(x, self.widths[0], "input")
        inp = (c.c_double * len(x))(*x)
        out = (c.c_double * self.widths[-1])()
        _check(self.native.predict(self._live(), inp, out))
        return tuple(out)

    def loss_gradient(self, rows, targets):
        x, y, n = _batch(rows, targets, self.widths[0], self.widths[-1])
        loss = c.c_double()
        grad = (c.c_double * self.parameter_count)()
        _check(self.native.gradient(self._live(), x, y, n, c.byref(loss), grad))
        return loss.value, tuple(grad)

    def step(self, rows, targets, *, method="rk4", time=0., step=.1, eta=1.):
        x, y, n = _batch(rows, targets, self.widths[0], self.widths[-1])
        if method not in METHODS:
            raise ValueError("Unknown integrator")
        _check(self.native.step(self._live(), x, y, n, METHODS[method], time, step, eta))

    def dynamic_step(self, rows, targets, *, mode="observe", method="rk4", step=.1,
                     eta=1., tau=.25, coupling=0., reduction=.5,
                     max_attempts=8, loss_tolerance=0., memory_threshold=0.):
        x, y, n = _batch(rows, targets, self.widths[0], self.widths[-1])
        if method not in METHODS:
            raise ValueError("Unknown integrator")
        d = _dyn(mode, eta, tau, coupling, reduction, max_attempts,
                 loss_tolerance, memory_threshold)
        obs = _Observation()
        _check(self.native.dynamic(self._live(), x, y, n, METHODS[method], c.byref(d),
              step, self._memory, len(self._memory), c.byref(self._time),
              c.byref(self._steps), c.byref(obs)))
        return {f: getattr(obs, f) for f, _ in obs._fields_}

    def train(self, rows, targets, *, mode="observe", method="rk4",
              eta=1., tau=.25, coupling=0., initial_memory=0., initial_time=0.,
              target_time=1., nominal_step=.1, max_proposals=100,
              reduction=.5, max_attempts=8, loss_tolerance=0., memory_threshold=0.):
        x, y, n = _batch(rows, targets, self.widths[0], self.widths[-1])
        if method not in METHODS:
            raise ValueError("Unknown integrator")
        d = _dyn(mode, eta, tau, coupling, reduction, max_attempts,
                 loss_tolerance, memory_threshold)
        config = _TrainingConfig(METHODS[method], d, initial_memory, initial_time,
                                 target_time, nominal_step, max_proposals)
        result = c.POINTER(_TrainingResult)()
        _check(self.native.train(self._live(), x, y, n, c.byref(config), c.byref(result)))
        if not result:
            raise RuntimeError("Native training returned no result")
        try:
            r = result.contents
            return {"status": r.status, "final_time": r.final_time,
                    "accepted": r.accepted, "rejected": r.rejected,
                    "initial_loss": r.initial_loss, "final_loss": r.final_loss,
                    "memory": tuple(r.memory[i] for i in range(r.parameter_count)),
                    "trace": tuple({f: getattr(r.trace[i], f)
                                    for f, _ in _TracePoint._fields_}
                                   for i in range(r.trace_count))}
        finally:
            self.native.train_free(result)

    def evaluate_actions(self, state, actions, allowed=None):
        state = _vec(state, name="state")
        actions = list(actions)
        if not actions:
            raise ValueError("At least one action required")
        action_width = len(actions[0])
        if len(state) + action_width != self.widths[0] or self.widths[-1] != 1:
            raise ValueError("Q model requires state+action input and scalar output")
        flat = tuple(v for row in actions for v in _vec(row, action_width, "action"))
        s = (c.c_double * len(state))(*state)
        a = (c.c_double * len(flat))(*flat)
        mask = None
        if allowed is not None:
            if len(allowed) != len(actions):
                raise ValueError("Invalid action mask length")
            mask = (c.c_ubyte * len(actions))(*(int(bool(v)) for v in allowed))
        values = (c.c_double * len(actions))()
        choice = c.c_size_t()
        _check(self.native.actions(self._live(), s, len(state), a, action_width,
                                   len(actions), mask, values, c.byref(choice)))
        return tuple(values), choice.value


def temporal_windows(native, series, lag, horizon=1):
    """C23 time-major multi-channel windows; independent of neural memory."""
    rows = list(series)
    if not rows or not isinstance(lag, int) or not isinstance(horizon, int) or lag < 1 or horizon < 1:
        raise ValueError("Invalid series/window dimensions")
    channels = len(rows[0])
    flat = tuple(v for row in rows for v in _vec(row, channels, "series"))
    count = len(rows) - lag - horizon + 1
    if count <= 0:
        raise ValueError("Series shorter than lag+horizon")
    x = (c.c_double * (count * lag * channels))()
    y = (c.c_double * (count * channels))()
    _check(native.windows((c.c_double * len(flat))(*flat), len(rows), channels,
                          lag, horizon, x, y))
    return (tuple(tuple(x[i*lag*channels:(i+1)*lag*channels]) for i in range(count)),
            tuple(tuple(y[i*channels:(i+1)*channels]) for i in range(count)))
