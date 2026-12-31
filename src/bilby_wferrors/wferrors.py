# Copyright (C) 2026  Max Melching, Harsh Narola, Sumit Kumar, Frank Ohme
#
# This program is free software; you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation; either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General
# Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.


from functools import partial
import re

from bilby.gw.conversion import _generate_all_cbc_parameters, convert_to_lal_binary_black_hole_parameters
from bilby.gw.source import gwsignal_binary_black_hole, lal_binary_black_hole
import numpy as np
from scipy.interpolate import CubicSpline


# Exported by the package, together with the single delta models (added below);
# the node models are made on access, see ``__getattr__``
__all__ = [
    "make_tapered_spline",
    "WFErrorModifierFD",
    "convert_to_lal_binary_black_hole_parameters_wferrors",
    "generate_all_bbh_parameters_wferrors",
]


# =========================================================
# Helper: smooth taper function
# =========================================================

def make_tapered_spline(x_nodes, y_nodes, taper_frac=0.05):
    x = np.asarray(x_nodes, dtype=float)
    y = np.asarray(y_nodes, dtype=float)
    x0, xN = x[0], x[-1]
    span = xN - x0
    if span <= 0:
        return lambda freqs: np.zeros_like(np.asarray(freqs, dtype=float))

    eps = taper_frac * span
    x_ext = np.concatenate(([x0 - eps], x, [xN + eps]))
    y_ext = np.concatenate(([0.0], y, [0.0]))

    cs = CubicSpline(x_ext, y_ext, bc_type=((1, 0.0), (1, 0.0)), extrapolate=True)

    def taper_window(f):
        f = np.asarray(f, dtype=float)
        w = np.ones_like(f)
        left = (f >= x0 - eps) & (f < x0)
        if np.any(left):
            u = (f[left] - (x0 - eps)) / eps
            w[left] = 0.5 * (1 - np.cos(np.pi * u))
        right = (f > xN) & (f <= xN + eps)
        if np.any(right):
            u = ((xN + eps) - f[right]) / eps
            w[right] = 0.5 * (1 - np.cos(np.pi * u))
        w[f < x0 - eps] = 0.0
        w[f > xN + eps] = 0.0
        return w

    def callable_spline(freqs):
        arr = np.asarray(freqs, dtype=float)
        scalar = False
        if arr.ndim == 0:
            arr = arr[None]
            scalar = True
        vals = cs(arr) * taper_window(arr)
        if scalar:
            return float(vals[0])
        return vals

    return callable_spline


class WFErrorModifierFD:
    """
    Precomputes and freezes waveform modification logic for bilby waveform plugin.

    Parameters
    ----------
    config : dict
        Waveform error parameters and settings, as passed to the source models.

    Notes
    -----
    This class evaluates all branching (if/else logic) *once* during initialization.
    The PE sampler then only calls the `apply()` method, which is fast.
    """

    def __init__(self, config):
        self.cfg = config

        # Validate error type once
        err = config.get("error_in_phase")
        if err not in ("relative", "absolute"):
            raise ValueError(f"error_in_phase must be 'relative' or 'absolute' (waveform argument), got {err!r}")
        self.error_in_phase = err

        # Separate errors for plus and cross polarization (``_plus``/``_cross`` parameters)
        self.two_pol = config.get("two_polarizations", False)

        # Select modification type
        modtype = config["modification_type"]

        if modtype == "cubic_spline":
            self._init_cubic_spline()

        elif modtype == "constant_shift":
            self._init_constant_shift()

        elif modtype == "cubic_spline_nodes":
            self._init_cubic_spline_nodes()

        else:
            raise TypeError(f"Unsupported modification_type '{modtype}'")

        self.frequency_array = config.get("frequency_array", None)

    # ---------------------------------------------------------
    # Initialization blocks for each modification model
    # ---------------------------------------------------------
    def _suffixes(self):
        return ("_plus", "_cross") if self.two_pol else ("", "")

    def _init_cubic_spline(self):
        cfg = self.cfg
        self.modtype = "cubic_spline"

        wf_nodal_points = cfg["nodal_points"]
        self.delta_amplitude = [
            make_tapered_spline(wf_nodal_points, cfg[f"delta_amplitude{s}"]) for s in self._suffixes()
        ]
        self.delta_phase = [
            make_tapered_spline(wf_nodal_points, cfg[f"delta_phase{s}"]) for s in self._suffixes()
        ]

    def _init_constant_shift(self):
        cfg = self.cfg
        self.modtype = "constant_shift"

        self.delta_amplitude = [float(cfg[f"delta_amplitude{s}"]) for s in self._suffixes()]
        self.delta_phase = [float(cfg[f"delta_phase{s}"]) for s in self._suffixes()]

    def _init_cubic_spline_nodes(self):
        cfg = self.cfg
        self.modtype = "cubic_spline_nodes"

        f_lo = cfg.get("minimum_frequency_wferror", cfg["minimum_frequency"])
        f_hi = cfg["maximum_frequency_wferror"]
        n = int(cfg["n_nodes_wferror"])

        # Log-spaced nodes
        wf_nodal_points = np.logspace(np.log10(f_lo), np.log10(f_hi), n)

        self.delta_amplitude = [
            make_tapered_spline(wf_nodal_points, [cfg[f"wferror_amplitude{s}_{i}"] for i in range(n)])
            for s in self._suffixes()
        ]
        self.delta_phase = [
            make_tapered_spline(wf_nodal_points, [cfg[f"wferror_phase{s}_{i}"] for i in range(n)])
            for s in self._suffixes()
        ]

    # ---------------------------------------------------------
    # Core method: Apply the modification to hp, hc
    # ---------------------------------------------------------
    def apply(self, hp, hc):
        """
        Apply the frozen amplitude-phase modifications.

        Parameters
        ----------
        hp, hc : dictionary of FrequencySeries
            Base waveform polarizations.

        Returns
        -------
        hp, hc : dictionary of FrequencySeries
            Modified waveform polarizations.
        """

        if self.modtype == "constant_shift":
            da_p, da_c = self.delta_amplitude
            dphi_p, dphi_c = self.delta_phase
        else:  # spline types
            freqs = self.frequency_array
            da_p, da_c = (spline(freqs) for spline in self.delta_amplitude)
            dphi_p, dphi_c = (spline(freqs) for spline in self.delta_phase)

        if self.error_in_phase == "relative":
            dphi_p *= np.unwrap(np.angle(hp))
            dphi_c *= np.unwrap(np.angle(hc))

        return dict(
            plus=hp * (1 + da_p) * np.exp(1j * dphi_p),
            cross=hc * (1 + da_c) * np.exp(1j * dphi_c)
        )


def _base_binary_black_hole_wferrors(
        source_model, frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kwargs):
    """
    Applies waveform errors to a bilby binary black hole ``source_model``.

    Parameters
    ==========
    source_model: callable
        bilby source model generating the baseline waveform, e.g.
        ``lal_binary_black_hole`` or ``gwsignal_binary_black_hole``.
    frequency_array, mass_1, ..., phase:
        As in ``source_model``.
    kwargs: dict
        Waveform error parameters (``wferror_*``, ``delta_amplitude*``,
        ``delta_phase*``) and settings of ``WFErrorModifierFD``. Everything
        else is passed on to ``source_model`` (see its docstring for the
        supported arguments).

    Returns
    =======
    dict: A dictionary with the modified plus and cross polarisation strain modes
    """
    # Only the rest is passed to the waveform (avoids bilby's "Unused
    # waveform_kwargs" warning)
    modifier_kwargs = {}
    for key in list(kwargs.keys()):
        if key.startswith(("wferror_", "delta_amplitude", "delta_phase")) or key in [
            "two_polarizations",
            "modification_type",
            "error_in_phase",
            "minimum_frequency_wferror",
            "maximum_frequency_wferror",
            "n_nodes_wferror",
            "nodal_points",
        ]:
            modifier_kwargs[key] = kwargs.pop(key)

    modifier_kwargs["frequency_array"] = frequency_array
    modifier_kwargs["minimum_frequency"] = kwargs.get("minimum_frequency", 20.0)  # bilby's default

    h = source_model(
        frequency_array=frequency_array, mass_1=mass_1, mass_2=mass_2,
        luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
        a_1=a_1, a_2=a_2, tilt_1=tilt_1, tilt_2=tilt_2, phi_12=phi_12,
        phi_jl=phi_jl, **kwargs)

    if h is None:
        # Error during WF generation, caught because catch_waveform_errors=True
        return None

    modifier = WFErrorModifierFD(modifier_kwargs)

    return modifier.apply(h["plus"], h["cross"])


_base_lal_binary_black_hole_wferrors = partial(
    _base_binary_black_hole_wferrors, lal_binary_black_hole)
_base_gwsignal_binary_black_hole_wferrors = partial(
    _base_binary_black_hole_wferrors, gwsignal_binary_black_hole)


def _with_fixed(kwargs, fixed):
    """
    Adds the arguments ``fixed`` by a source model to ``kwargs``. Raises if
    ``kwargs`` has different values (e.g. from the waveform arguments), since
    a mismatch can go unnoticed otherwise (say ``n_nodes_wferror=4`` with a
    10 node model only uses the first 4 nodes).
    """
    for key, value in fixed.items():
        if kwargs.setdefault(key, value) != value:
            raise ValueError(f"{key}={kwargs[key]!r} does not match the source model, which uses {value!r}")
    return kwargs


def _make_waveform(name, base_fn, wferror_params, **fixed):
    """
    Makes the source model ``name``, i.e. ``base_fn`` with ``wferror_params``
    as explicit arguments (bilby infers the sampled parameters from the
    signature) and the arguments ``fixed``, and adds it to this module.
    """
    code = f"""
def {name}(frequency_array, mass_1, mass_2, luminosity_distance,
           a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
           {"".join(f"{p}, " for p in wferror_params)}**kwargs):
    kwargs |= dict({", ".join(f"{p}={p}" for p in wferror_params)})
    return base_fn(frequency_array, mass_1, mass_2, luminosity_distance,
                   a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
                   **_with_fixed(kwargs, fixed))
"""
    ns = {'base_fn': base_fn, '_with_fixed': _with_fixed, 'fixed': fixed}
    exec(code, ns)
    func = ns[name]
    # -- Some things to make pickling work
    func.__module__ = __name__
    globals()[name] = func
    return func


# Same models for LAL and gwsignal, each with common or separate (_2p) errors
# for plus and cross polarization
_BASE_FNS = {
    "lal_binary_black_hole": _base_lal_binary_black_hole_wferrors,
    "gwsignal_binary_black_hole": _base_gwsignal_binary_black_hole_wferrors,
}

# No sampled errors, i.e. everything (e.g. nodal_points and arrays of errors for
# cubic_spline) comes from the waveform arguments; for fixed errors, like pycbc's
# wferrors with static params
for _model, _base_fn in _BASE_FNS.items():
    _make_waveform(f"{_model}_wferrors", _base_fn, [])
    __all__.append(f"{_model}_wferrors")

# Single constant shift
for _model, _base_fn in _BASE_FNS.items():
    for _2p in ("", "_2p"):
        _suffixes = ("_plus", "_cross") if _2p else ("",)
        _name = f"{_model}_wferrors_single_delta{_2p}"
        _make_waveform(
            _name, _base_fn, [f"delta_{q}{s}" for s in _suffixes for q in ("phase", "amplitude")],
            two_polarizations=bool(_2p), modification_type="constant_shift")
        __all__.append(_name)

# Cubic spline nodes, e.g. lal_binary_black_hole_wferrors_10_nodes_2p
_NODES_MODEL = re.compile(rf"({'|'.join(_BASE_FNS)})_wferrors_([1-9][0-9]*)_nodes(_2p)?")


def __getattr__(name):
    """
    Makes the cubic spline node models on first access, for any number of
    nodes (each needs its own signature, so we cannot make all of them).
    """
    match = _NODES_MODEL.fullmatch(name)
    if match is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    model, n, two_pol = match[1], int(match[2]), match[3] is not None
    suffixes = ("_plus", "_cross") if two_pol else ("",)
    wferror_params = [f"wferror_{q}{s}_{i}" for s in suffixes for q in ("amplitude", "phase") for i in range(n)]
    return _make_waveform(
        name, _BASE_FNS[model], wferror_params,
        two_polarizations=two_pol, modification_type="cubic_spline_nodes", n_nodes_wferror=n)


# -- Custom conversion function
def convert_to_lal_binary_black_hole_parameters_wferrors(parameters):
    """
    Converts to lal BBH parameters, passing waveform error parameters through unchanged.

    Needed because bilby's conversion treats ``delta_phase`` as its own phase
    reparametrization, i.e. it would overwrite ``phase``.
    """
    parameters = parameters.copy()
    wferror_params = {
        key: parameters.pop(key)
        for key in list(parameters)
        if key.startswith(("wferror_", "delta_amplitude", "delta_phase"))
    }
    converted_parameters, added_keys = convert_to_lal_binary_black_hole_parameters(parameters)
    for key, value in wferror_params.items():
        converted_parameters[key] = value
    return converted_parameters, added_keys


def generate_all_bbh_parameters_wferrors(sample, likelihood=None, priors=None, npool=1):
    """
    Same as bilby's ``generate_all_bbh_parameters``, but using
    ``convert_to_lal_binary_black_hole_parameters_wferrors``.

    Needed for posterior post-processing (e.g. bilby_pipe's generation-function),
    where bilby's default would overwrite ``phase`` if ``delta_phase`` is sampled.
    """
    waveform_defaults = {
        'reference_frequency': 50.0, 'waveform_approximant': 'IMRPhenomPv2',
        'minimum_frequency': 20.0}
    return _generate_all_cbc_parameters(
        sample, defaults=waveform_defaults,
        base_conversion=convert_to_lal_binary_black_hole_parameters_wferrors,
        likelihood=likelihood, priors=priors, npool=npool)
