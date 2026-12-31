from bilby.gw.source import gwsignal_binary_black_hole, _base_lal_cbc_fd_waveform
import numpy as np
from scipy.interpolate import CubicSpline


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
        The dictionary of parameters passed from the PyCBC waveform generator.

    Notes
    -----
    This class evaluates all branching (if/else logic) *once* during initialization.
    The PE sampler then only calls the `apply()` method, which is fast.
    """

    def __init__(self, config):
        self.cfg = config

        # Validate error type once
        err = config["error_in_phase"]
        if err not in ("relative", "absolute"):
            raise ValueError("error_in_phase must be 'relative' or 'absolute'")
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

    # ======================================================================
    # Smooth Tapered Spline Constructor
    # ======================================================================

    def _make_zero_extended_tapered_spline(self, x, y, taper_fraction=0.05):
        """
        Build a cubic spline that:
          - interpolates data inside [x0, xN]
          - applies a smooth cosine taper to 0 outside
          - is exactly zero beyond the taper region

        taper_fraction : float
            Fraction of the x-range used as taper width.
        """
        x0, xN = float(x[0]), float(x[-1])
        L = xN - x0
        eps = taper_fraction * L    # width of taper region

        # Extended nodes for cubic spline stability and smoothness
        x_ext = np.concatenate(([x0 - eps], x, [xN + eps]))
        y_ext = np.concatenate(([0.0], y, [0.0]))

        # Cubic spline with clamped derivatives at the boundaries
        cs = CubicSpline(x_ext, y_ext, bc_type=((1, 0.0), (1, 0.0)))

        # ---------- Taper window ----------
        def taper_window(f):
            f = np.asarray(f, dtype=float)
            w = np.ones_like(f)

            # Left taper (x0−eps → x0)
            left = (f >= x0 - eps) & (f < x0)
            if np.any(left):
                u = (f[left] - (x0 - eps)) / eps
                w[left] = 0.5 * (1 - np.cos(np.pi * u))

            # Right taper (xN → xN+eps)
            right = (f > xN) & (f <= xN + eps)
            if np.any(right):
                u = ((xN + eps) - f[right]) / eps
                w[right] = 0.5 * (1 - np.cos(np.pi * u))

            # Zero outside taper region
            w[f < (x0 - eps)] = 0.0
            w[f > (xN + eps)] = 0.0

            return w

        # ---------- Callable spline with taper ----------
        def spline_callable(freqs):
            arr = np.asarray(freqs, dtype=float)

            # raw cubic spline
            vals = cs(arr)

            # apply smooth taper
            vals *= taper_window(arr)

            return vals

        return spline_callable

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


def _gwsignal_black_hole_with_amplitude_phase_modification_base(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kwargs):
        # TODO: check which have to be added (apparently some function uses inspect to check which are passed from sampler)
    """ A Binary Black Hole waveform model using GWsignal

    Parameters
    ==========
    frequency_array: array_like
        The frequencies at which we want to calculate the strain
    mass_1: float
        The mass of the heavier object in solar masses
    mass_2: float
        The mass of the lighter object in solar masses
    luminosity_distance: float
        The luminosity distance in megaparsec
    a_1: float
        Dimensionless primary spin magnitude
    tilt_1: float
        Primary tilt angle
    phi_12: float
        Azimuthal angle between the two component spins
    a_2: float
        Dimensionless secondary spin magnitude
    tilt_2: float
        Secondary tilt angle
    phi_jl: float
        Azimuthal angle between the total binary angular momentum and the
        orbital angular momentum
    theta_jn: float
        Angle between the total binary angular momentum and the line of sight
    phase: float
        The phase at reference frequency or peak amplitude (depends on waveform)
    kwargs: dict
        Optional keyword arguments
        Supported arguments:

        - waveform_approximant
        - reference_frequency
        - minimum_frequency
        - maximum_frequency
        - catch_waveform_errors
        - pn_spin_order
        - pn_tidal_order
        - pn_phase_order
        - pn_amplitude_order
        - mode_array:
          Activate a specific mode array and evaluate the model using those
          modes only.  e.g. waveform_arguments =
          dict(waveform_approximant='IMRPhenomHM', mode_array=[[2,2],[2,-2])
          returns the 22 and 2-2 modes only of IMRPhenomHM.  You can only
          specify modes that are included in that particular model.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[2,-2],[5,5],[5,-5]]) is not allowed because the
          55 modes are not included in this model.  Be aware that some models
          only take positive modes and return the positive and the negative
          mode together, while others need to call both.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[4,-4]]) returns the 22 and 2-2 of IMRPhenomHM.
          However, waveform_arguments =
          dict(waveform_approximant='IMRPhenomXHM', mode_array=[[2,2],[4,-4]])
          returns the 22 and 4-4 of IMRPhenomXHM.
        - lal_waveform_dictionary:
          A dictionary (lal.Dict) of arguments passed to the lalsimulation
          waveform generator. The arguments are specific to the waveform used.

    Returns
    =======
    dict: A dictionary with the plus and cross polarisation strain modes
    """
    waveform_kwargs = dict(
        waveform_approximant='IMRPhenomPv2', reference_frequency=50.0,
        minimum_frequency=20.0, maximum_frequency=frequency_array[-1],
        catch_waveform_errors=False, pn_spin_order=-1, pn_tidal_order=-1,
        pn_phase_order=-1, pn_amplitude_order=0)

    # Parsing kwargs to extract WFErrorModifierFD parameters
    modifier_kwargs = {}
    for key in list(kwargs.keys()):
        if key.startswith(("wferror_", "delta_amplitude", "delta_phase")) or key in [
            "two_polarizations",
            "modification_type",
            "error_in_phase",
            # "frequency_array",
            # "minimum_frequency",
            "minimum_frequency_wferror",
            "maximum_frequency_wferror",
            "n_nodes_wferror",
            "nodal_points",
        ]:
            modifier_kwargs[key] = kwargs.pop(key)
        else:
            waveform_kwargs[key] = kwargs.pop(key)

    modifier_kwargs["frequency_array"] = frequency_array
    modifier_kwargs["minimum_frequency"] = waveform_kwargs["minimum_frequency"]

    h = gwsignal_binary_black_hole(
        frequency_array=frequency_array, mass_1=mass_1, mass_2=mass_2,
        luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
        a_1=a_1, a_2=a_2, tilt_1=tilt_1, tilt_2=tilt_2, phi_12=phi_12,
        phi_jl=phi_jl, **waveform_kwargs)

    if h is None:
        # Error during WF generation, but catch_waveform_errors=False
        return None

    modifier = WFErrorModifierFD(modifier_kwargs)

    return modifier.apply(h["plus"], h["cross"])


def _base_lal_binary_black_hole_with_amplitude_phase_modification(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kwargs):
    """ A Binary Black Hole waveform model using lalsimulation

    Parameters
    ==========
    frequency_array: array_like
        The frequencies at which we want to calculate the strain
    mass_1: float
        The mass of the heavier object in solar masses
    mass_2: float
        The mass of the lighter object in solar masses
    luminosity_distance: float
        The luminosity distance in megaparsec
    a_1: float
        Dimensionless primary spin magnitude
    tilt_1: float
        Primary tilt angle
    phi_12: float
        Azimuthal angle between the two component spins
    a_2: float
        Dimensionless secondary spin magnitude
    tilt_2: float
        Secondary tilt angle
    phi_jl: float
        Azimuthal angle between the total binary angular momentum and the
        orbital angular momentum
    theta_jn: float
        Angle between the total binary angular momentum and the line of sight
    phase: float
        The phase at reference frequency or peak amplitude (depends on waveform)
    kwargs: dict
        Optional keyword arguments
        Supported arguments:

        - waveform_approximant
        - reference_frequency
        - minimum_frequency
        - maximum_frequency
        - catch_waveform_errors
        - pn_spin_order
        - pn_tidal_order
        - pn_phase_order
        - pn_amplitude_order
        - mode_array:
          Activate a specific mode array and evaluate the model using those
          modes only.  e.g. waveform_arguments =
          dict(waveform_approximant='IMRPhenomHM', mode_array=[[2,2],[2,-2])
          returns the 22 and 2-2 modes only of IMRPhenomHM.  You can only
          specify modes that are included in that particular model.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[2,-2],[5,5],[5,-5]]) is not allowed because the
          55 modes are not included in this model.  Be aware that some models
          only take positive modes and return the positive and the negative
          mode together, while others need to call both.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[4,-4]]) returns the 22 and 2-2 of IMRPhenomHM.
          However, waveform_arguments =
          dict(waveform_approximant='IMRPhenomXHM', mode_array=[[2,2],[4,-4]])
          returns the 22 and 4-4 of IMRPhenomXHM.
        - lal_waveform_dictionary:
          A dictionary (lal.Dict) of arguments passed to the lalsimulation
          waveform generator. The arguments are specific to the waveform used.

    Returns
    =======
    dict: A dictionary with the plus and cross polarisation strain modes
    """
    waveform_kwargs = dict(
        waveform_approximant='IMRPhenomPv2', reference_frequency=50.0,
        minimum_frequency=20.0, maximum_frequency=frequency_array[-1],
        catch_waveform_errors=False, pn_spin_order=-1, pn_tidal_order=-1,
        pn_phase_order=-1, pn_amplitude_order=0)

    # Parsing kwargs to extract WFErrorModifierFD parameters; only the rest is
    # passed to the waveform (avoids bilby's "Unused waveform_kwargs" warning)
    modifier_kwargs = {}
    for key in list(kwargs.keys()):
        if key.startswith(("wferror_", "delta_amplitude", "delta_phase")) or key in [
            "two_polarizations",
            "modification_type",
            "error_in_phase",
            # "frequency_array",
            # "minimum_frequency",
            "minimum_frequency_wferror",
            "maximum_frequency_wferror",
            "n_nodes_wferror",
            "nodal_points",
        ]:
            modifier_kwargs[key] = kwargs.pop(key)
        else:
            waveform_kwargs[key] = kwargs.pop(key)

    modifier_kwargs["frequency_array"] = frequency_array
    modifier_kwargs["minimum_frequency"] = waveform_kwargs["minimum_frequency"]

    h = _base_lal_cbc_fd_waveform(
        frequency_array=frequency_array, mass_1=mass_1, mass_2=mass_2,
        luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
        a_1=a_1, a_2=a_2, tilt_1=tilt_1, tilt_2=tilt_2, phi_12=phi_12,
        phi_jl=phi_jl, **waveform_kwargs)

    if h is None:
        # Error during WF generation, but catch_waveform_errors=False
        return None

    modifier = WFErrorModifierFD(modifier_kwargs)

    return modifier.apply(h["plus"], h["cross"])


def _make_nodal_waveform(base_fn, n_nodes, two_polarizations=False):
    suffixes = ("_plus", "_cross") if two_polarizations else ("",)
    node_params = [f"wferror_{q}{s}_{i}" for s in suffixes for q in ("amplitude", "phase") for i in range(n_nodes)]
    sig = r"{" + ", ".join(f"\"{p}\": {p}" for p in node_params) + r"}"
    if two_polarizations:
        sig = sig[:-1] + ', "two_polarizations": True}'
    collect = f"{', '.join(node_params)}"
    func_name = f"_nodal_waveform_{n_nodes}_nodes" + ("_2p" if two_polarizations else "")

    code = f"""
def {func_name}(frequency_array, mass_1, mass_2, luminosity_distance,
             a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
             {collect}, **kwargs):
    kwargs |= {sig}
    return base_fn(frequency_array, mass_1, mass_2, luminosity_distance,
                   a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
                   **kwargs)
"""
    ns = {'base_fn': base_fn}
    exec(code, ns)
    func = ns[func_name]
    # -- Some things to make pickling work
    func.__module__ = __name__
    func.__qualname__ = func_name
    globals()[func_name] = func
    return func


# -- LAL
def lal_binary_black_hole_with_amplitude_phase_modification_single_delta(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
        delta_phase, delta_amplitude, **kwargs,
    ):
    return _base_lal_binary_black_hole_with_amplitude_phase_modification(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, delta_phase=delta_phase,
        delta_amplitude=delta_amplitude, **kwargs)

lal_binary_black_hole_with_amplitude_phase_modification_1_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=1)
lal_binary_black_hole_with_amplitude_phase_modification_2_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=2)
lal_binary_black_hole_with_amplitude_phase_modification_3_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=3)
lal_binary_black_hole_with_amplitude_phase_modification_4_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=4)
lal_binary_black_hole_with_amplitude_phase_modification_5_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=5)
lal_binary_black_hole_with_amplitude_phase_modification_6_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=6)
lal_binary_black_hole_with_amplitude_phase_modification_7_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=7)
lal_binary_black_hole_with_amplitude_phase_modification_8_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=8)
lal_binary_black_hole_with_amplitude_phase_modification_9_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=9)
lal_binary_black_hole_with_amplitude_phase_modification_10_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=10)
lal_binary_black_hole_with_amplitude_phase_modification_11_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=11)
lal_binary_black_hole_with_amplitude_phase_modification_12_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=12)
lal_binary_black_hole_with_amplitude_phase_modification_13_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=13)
lal_binary_black_hole_with_amplitude_phase_modification_14_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=14)
lal_binary_black_hole_with_amplitude_phase_modification_15_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=15)
lal_binary_black_hole_with_amplitude_phase_modification_16_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=16)
lal_binary_black_hole_with_amplitude_phase_modification_17_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=17)
lal_binary_black_hole_with_amplitude_phase_modification_18_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=18)
lal_binary_black_hole_with_amplitude_phase_modification_19_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=19)
lal_binary_black_hole_with_amplitude_phase_modification_20_nodes = _make_nodal_waveform(_base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=20)


# -- LAL, separate errors for plus and cross polarization
def lal_binary_black_hole_with_amplitude_phase_modification_single_delta_2p(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
        delta_phase_plus, delta_amplitude_plus, delta_phase_cross, delta_amplitude_cross, **kwargs,
    ):
    return _base_lal_binary_black_hole_with_amplitude_phase_modification(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
        delta_phase_plus=delta_phase_plus, delta_amplitude_plus=delta_amplitude_plus,
        delta_phase_cross=delta_phase_cross, delta_amplitude_cross=delta_amplitude_cross,
        two_polarizations=True, **kwargs)

for _n in range(1, 21):
    globals()[f"lal_binary_black_hole_with_amplitude_phase_modification_{_n}_nodes_2p"] = _make_nodal_waveform(
        _base_lal_binary_black_hole_with_amplitude_phase_modification, n_nodes=_n, two_polarizations=True)


# -- Custom conversion function
from bilby.gw.conversion import convert_to_lal_binary_black_hole_parameters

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


from bilby.gw.conversion import _generate_all_cbc_parameters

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
