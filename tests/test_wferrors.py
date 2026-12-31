import unittest
import logging
import pickle
import subprocess
import sys
import pytest

import bilby
import bilby_wferrors
import lal
import lalsimulation

import numpy as np
from copy import copy


class TestAmpPhaseModLalBBH(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(
            mass_1=30.0,
            mass_2=30.0,
            luminosity_distance=400.0,
            a_1=0.4,
            tilt_1=0.2,
            phi_12=1.0,
            a_2=0.8,
            tilt_2=2.7,
            phi_jl=2.9,
            theta_jn=0.3,
            phase=0.0,
        )
        self.waveform_kwargs = dict(
            waveform_approximant="IMRPhenomXPHM",
            reference_frequency=50.0,
            minimum_frequency=20.0,
            catch_waveform_errors=True,
            modification_type="constant_shift",
            error_in_phase="relative",
            delta_amplitude=0.1,
            delta_phase=0.5,
        )
        self.frequency_array = bilby.core.utils.create_frequency_series(2048, 4)
        self.bad_parameters = copy(self.parameters)
        self.bad_parameters["mass_1"] = -30.0

    def tearDown(self):
        del self.parameters
        del self.waveform_kwargs
        del self.frequency_array
        del self.bad_parameters

    def test_amp_phase_bbh_lal_works_runs_valid_parameters(self):
        self.parameters.update(self.waveform_kwargs)
        self.assertIsInstance(
            bilby_wferrors.wferrors._base_lal_binary_black_hole_wferrors(
                self.frequency_array, **self.parameters
            ),
            dict,
        )

    def test_waveform_error_catching(self):
        self.bad_parameters.update(self.waveform_kwargs)
        self.assertIsNone(
            bilby_wferrors.wferrors._base_lal_binary_black_hole_wferrors(
                self.frequency_array, **self.bad_parameters
            )
        )

    def test_waveform_error_raising(self):
        raise_error_parameters = copy(self.bad_parameters)
        raise_error_parameters.update(self.waveform_kwargs)
        raise_error_parameters["catch_waveform_errors"] = False
        with self.assertRaises(Exception):
            bilby_wferrors.wferrors._base_lal_binary_black_hole_wferrors(
                self.frequency_array, **raise_error_parameters
            )

    def test_no_mod_consistency(self):
        self.parameters.update(self.waveform_kwargs)
        self.parameters.update(
            dict(delta_amplitude=0.0, delta_phase=0.0)
        )
        hpc_lal_mod = bilby_wferrors.wferrors._base_lal_binary_black_hole_wferrors(
            self.frequency_array, **self.parameters
        )
        # bilby raises for unused waveform kwargs
        for key in ("modification_type", "error_in_phase", "delta_amplitude", "delta_phase"):
            self.parameters.pop(key)
        hpc_lal = bilby.gw.source.lal_binary_black_hole(
            self.frequency_array, **self.parameters
        )
        np.testing.assert_allclose(hpc_lal_mod["plus"], hpc_lal["plus"], atol=0, rtol=1e-7)
        np.testing.assert_allclose(hpc_lal_mod["cross"], hpc_lal["cross"], atol=0, rtol=1e-7)

    def test_different_mod_consistency(self):
        self.parameters.update(self.waveform_kwargs)

        for mod_params in [
            dict(modification_type="constant_shift", error_in_phase="relative", delta_amplitude=0.1, delta_phase=0.0),
            dict(modification_type="constant_shift", error_in_phase="absolute", delta_amplitude=0.1, delta_phase=0.0),
            dict(
                modification_type="cubic_spline_nodes",
                n_nodes_wferror=2,
                maximum_frequency_wferror=512.0,
                wferror_amplitude_0=0.1,
                wferror_phase_0=0.5,
                wferror_amplitude_1=0.1,
                wferror_phase_1=0.5,
            ),
            dict(
                modification_type="cubic_spline",
                nodal_points=np.array([20.0, 100.0, 512.0]),
                delta_amplitude=np.array([0.1, -0.1, 0.0]),
                delta_phase=np.array([0.5, -0.5, 0.0]),
            ),
        ]:
            self.parameters.update(mod_params)
            bilby_wferrors.wferrors._base_lal_binary_black_hole_wferrors(
                self.frequency_array, **self.parameters
            )


class TestAmpPhaseModGWSignalBBH(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(
            mass_1=30.0,
            mass_2=30.0,
            luminosity_distance=400.0,
            a_1=0.4,
            tilt_1=0.2,
            phi_12=1.0,
            a_2=0.8,
            tilt_2=2.7,
            phi_jl=2.9,
            theta_jn=0.3,
            phase=0.0,
        )
        self.waveform_kwargs = dict(
            waveform_approximant="IMRPhenomXPHM",
            reference_frequency=50.0,
            minimum_frequency=20.0,
            catch_waveform_errors=True,
            modification_type="constant_shift",
            error_in_phase="relative",
            delta_amplitude=0.1,
            delta_phase=0.5,
        )
        self.frequency_array = bilby.core.utils.create_frequency_series(2048, 4)
        self.bad_parameters = copy(self.parameters)
        self.bad_parameters["mass_1"] = -30.0

    def tearDown(self):
        del self.parameters
        del self.waveform_kwargs
        del self.frequency_array
        del self.bad_parameters

    def test_amp_phase_bbh_gwsignal_works_runs_valid_parameters(self):
        self.parameters.update(self.waveform_kwargs)
        self.assertIsInstance(
            bilby_wferrors.wferrors._base_gwsignal_binary_black_hole_wferrors(
                self.frequency_array, **self.parameters
            ),
            dict,
        )

    def test_waveform_error_catching(self):
        self.bad_parameters.update(self.waveform_kwargs)
        self.assertIsNone(
            bilby_wferrors.wferrors._base_gwsignal_binary_black_hole_wferrors(
                self.frequency_array, **self.bad_parameters
            )
        )

    def test_waveform_error_raising(self):
        raise_error_parameters = copy(self.bad_parameters)
        raise_error_parameters.update(self.waveform_kwargs)
        raise_error_parameters["catch_waveform_errors"] = False
        with self.assertRaises(Exception):
            bilby_wferrors.wferrors._base_gwsignal_binary_black_hole_wferrors(
                self.frequency_array, **raise_error_parameters
            )

    def test_no_mod_consistency(self):
        self.parameters.update(self.waveform_kwargs)
        self.parameters.update(
            dict(delta_amplitude=0.0, delta_phase=0.0)
        )
        hpc_gwsignal_mod = bilby_wferrors.wferrors._base_gwsignal_binary_black_hole_wferrors(
            self.frequency_array, **self.parameters
        )
        self.parameters.pop("modification_type")
        self.parameters.pop("error_in_phase")
        self.parameters.pop("delta_amplitude")
        self.parameters.pop("delta_phase")
        hpc_gwsignal = bilby.gw.source.gwsignal_binary_black_hole(
            self.frequency_array, **self.parameters
        )
        np.testing.assert_allclose(hpc_gwsignal_mod["plus"], hpc_gwsignal["plus"], atol=0, rtol=1e-7)
        np.testing.assert_allclose(hpc_gwsignal_mod["cross"], hpc_gwsignal["cross"], atol=0, rtol=1e-7)

    def test_different_mod_consistency(self):
        self.parameters.update(self.waveform_kwargs)

        for mod_params in [
            dict(modification_type="constant_shift", error_in_phase="relative", delta_amplitude=0.1, delta_phase=0.0),
            dict(modification_type="constant_shift", error_in_phase="absolute", delta_amplitude=0.1, delta_phase=0.0),
            dict(
                modification_type="cubic_spline_nodes",
                n_nodes_wferror=2,
                maximum_frequency_wferror=512.0,
                wferror_amplitude_0=0.1,
                wferror_phase_0=0.5,
                wferror_amplitude_1=0.1,
                wferror_phase_1=0.5,
            ),
            dict(
                modification_type="cubic_spline",
                nodal_points=np.array([20.0, 100.0, 512.0]),
                delta_amplitude=np.array([0.1, -0.1, 0.0]),
                delta_phase=np.array([0.5, -0.5, 0.0]),
            ),
        ]:
            self.parameters.update(mod_params)
            bilby_wferrors.wferrors._base_gwsignal_binary_black_hole_wferrors(
                self.frequency_array, **self.parameters
            )


class TestSourceModels(unittest.TestCase):
    def test_gwsignal_models_match_lal(self):
        """Make sure every LAL model has a gwsignal counterpart with the same parameters."""
        lal_models = [
            f"lal_binary_black_hole_wferrors_{kind}{s}"
            for kind in ("single_delta", "1_nodes", "4_nodes", "37_nodes") for s in ("", "_2p")
        ]
        for name in lal_models:
            lal_fn = getattr(bilby_wferrors, name)
            gwsignal_fn = getattr(bilby_wferrors, name.replace("lal_", "gwsignal_"))
            self.assertEqual(
                bilby.core.utils.infer_parameters_from_function(lal_fn),
                bilby.core.utils.infer_parameters_from_function(gwsignal_fn),
            )
            self.assertIs(pickle.loads(pickle.dumps(gwsignal_fn)), gwsignal_fn)

    def test_node_models(self):
        """Make sure node models are made on access, with the right parameters, and only for valid names."""
        fn = bilby_wferrors.lal_binary_black_hole_wferrors_3_nodes_2p
        self.assertIs(bilby_wferrors.lal_binary_black_hole_wferrors_3_nodes_2p, fn)  # made once
        self.assertEqual(fn.__name__, "lal_binary_black_hole_wferrors_3_nodes_2p")
        wferror_params = {p for p in bilby.core.utils.infer_parameters_from_function(fn) if p.startswith("wferror_")}
        self.assertEqual(
            wferror_params,
            {f"wferror_{q}_{s}_{i}" for q in ("amplitude", "phase") for s in ("plus", "cross") for i in range(3)},
        )
        for name in ("lal_binary_black_hole_wferrors_0_nodes", "lal_binary_black_hole_wferrors_03_nodes",
                     "lal_binary_black_hole_wferrors_nodes", "lal_binary_black_hole_wferrors_3_nodes_3p",
                     "tidal_binary_black_hole_wferrors_3_nodes"):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                getattr(bilby_wferrors, name)

    def test_fixed_arguments(self):
        """Make sure models set their own modification type and node number, and reject different ones."""
        frequency_array = bilby.core.utils.create_frequency_series(2048, 4)
        parameters = dict(
            mass_1=30.0, mass_2=30.0, luminosity_distance=400.0, a_1=0.4, tilt_1=0.2,
            phi_12=1.0, a_2=0.8, tilt_2=2.7, phi_jl=2.9, theta_jn=0.3, phase=0.0,
            waveform_approximant="IMRPhenomXPHM", error_in_phase="absolute", maximum_frequency_wferror=512.0,
        )
        nodes = bilby_wferrors.lal_binary_black_hole_wferrors_10_nodes
        node_parameters = parameters | {f"wferror_{q}_{i}": 0.05 for q in ("amplitude", "phase") for i in range(10)}
        delta = bilby_wferrors.lal_binary_black_hole_wferrors_single_delta_2p
        delta_parameters = parameters | {f"delta_{q}_{s}": 0.05 for q in ("amplitude", "phase") for s in ("plus", "cross")}

        np.testing.assert_array_equal(
            nodes(frequency_array, **node_parameters)["plus"],
            nodes(frequency_array, **node_parameters, n_nodes_wferror=10, modification_type="cubic_spline_nodes")["plus"],
        )
        self.assertIsInstance(delta(frequency_array, **delta_parameters), dict)

        for fn, fn_parameters, wrong in [
            (nodes, node_parameters, dict(n_nodes_wferror=4)),
            (nodes, node_parameters, dict(modification_type="constant_shift")),
            (nodes, node_parameters, dict(two_polarizations=True)),
            (delta, delta_parameters, dict(two_polarizations=False)),
        ]:
            with self.subTest(fn=fn.__name__, **wrong), self.assertRaises(ValueError):
                fn(frequency_array, **fn_parameters, **wrong)

    def test_error_in_phase(self):
        """Make sure a missing or wrong ``error_in_phase`` raises a clear error."""
        parameters = dict(
            mass_1=30.0, mass_2=30.0, luminosity_distance=400.0, a_1=0.4, tilt_1=0.2,
            phi_12=1.0, a_2=0.8, tilt_2=2.7, phi_jl=2.9, theta_jn=0.3, phase=0.0,
            delta_amplitude=0.1, delta_phase=0.1, waveform_approximant="IMRPhenomXPHM",
        )
        frequency_array = bilby.core.utils.create_frequency_series(2048, 4)
        model = bilby_wferrors.lal_binary_black_hole_wferrors_single_delta
        for extra in ({}, {"error_in_phase": "rel"}):
            with self.subTest(**extra), self.assertRaisesRegex(ValueError, "error_in_phase"):
                model(frequency_array, **parameters, **extra)

    def test_fixed_errors(self):
        """Make sure the plain models apply errors given entirely as waveform arguments (as from bilby_pipe)."""
        from bilby_pipe.utils import convert_string_to_dict

        parameters = dict(
            mass_1=30.0, mass_2=30.0, luminosity_distance=400.0, a_1=0.4, tilt_1=0.2,
            phi_12=1.0, a_2=0.8, tilt_2=2.7, phi_jl=2.9, theta_jn=0.3, phase=0.0,
        )
        # bilby_pipe gives lists of strings here
        waveform_arguments = convert_string_to_dict(
            "{modification_type: cubic_spline, error_in_phase: absolute, nodal_points: [20, 100, 500],"
            " delta_amplitude: [0.1, -0.1, 0.05], delta_phase: [0.2, 0.0, -0.2]}"
        ) | dict(waveform_approximant="IMRPhenomXPHM")
        spline = bilby_wferrors.make_tapered_spline
        nodes = [20.0, 100.0, 500.0]

        for model in ("lal", "gwsignal"):
            with self.subTest(model=model):
                wfg = bilby.gw.WaveformGenerator(
                    duration=4, sampling_frequency=2048,
                    frequency_domain_source_model=getattr(bilby_wferrors, f"{model}_binary_black_hole_wferrors"),
                    parameter_conversion=bilby_wferrors.convert_to_lal_binary_black_hole_parameters_wferrors,
                    waveform_arguments=waveform_arguments,
                )
                h = wfg.frequency_domain_strain(parameters)
                h0 = getattr(bilby.gw.source, f"{model}_binary_black_hole")(
                    wfg.frequency_array, **parameters, waveform_approximant="IMRPhenomXPHM")
                factor = (1 + spline(nodes, [0.1, -0.1, 0.05])(wfg.frequency_array)) * np.exp(
                    1j * spline(nodes, [0.2, 0.0, -0.2])(wfg.frequency_array))
                for pol in ("plus", "cross"):
                    np.testing.assert_allclose(h[pol], h0[pol] * factor, atol=0, rtol=1e-10)

    def test_node_models_fresh_process(self):
        """Make sure pickled node models and bilby_pipe paths resolve in a process that never made them."""
        fn = bilby_wferrors.gwsignal_binary_black_hole_wferrors_17_nodes_2p
        code = (
            "import pickle, sys; from bilby_pipe.utils import get_function_from_string_path as get;"
            "fn = pickle.loads(sys.stdin.buffer.read());"
            "assert fn is get('bilby_wferrors.gwsignal_binary_black_hole_wferrors_17_nodes_2p'), fn"
        )
        subprocess.run([sys.executable, "-c", code], input=pickle.dumps(fn), check=True)

    def test_gwsignal_nodes_2p(self):
        """Make sure the gwsignal 2p node model runs in a ``WaveformGenerator`` and equals LAL."""
        n = 10
        parameters = dict(
            mass_1=30.0, mass_2=30.0, luminosity_distance=400.0, a_1=0.4, tilt_1=0.2,
            phi_12=1.0, a_2=0.8, tilt_2=2.7, phi_jl=2.9, theta_jn=0.3, phase=0.0,
        )
        for s in ("_plus", "_cross"):
            for i in range(n):
                parameters[f"wferror_amplitude{s}_{i}"] = 0.05 * (-1) ** i
                parameters[f"wferror_phase{s}_{i}"] = 0.1 * (-1) ** i
        waveform_arguments = dict(
            waveform_approximant="IMRPhenomXPHM",
            modification_type="cubic_spline_nodes",
            error_in_phase="absolute",
            n_nodes_wferror=n,
            maximum_frequency_wferror=512.0,
        )
        h = {}
        for model in ("lal", "gwsignal"):
            wfg = bilby.gw.WaveformGenerator(
                duration=4, sampling_frequency=2048,
                frequency_domain_source_model=getattr(
                    bilby_wferrors,
                    f"{model}_binary_black_hole_wferrors_{n}_nodes_2p",
                ),
                parameter_conversion=bilby_wferrors.convert_to_lal_binary_black_hole_parameters_wferrors,
                waveform_arguments=waveform_arguments,
            )
            h[model] = wfg.frequency_domain_strain(parameters)
        for pol in ("plus", "cross"):
            # Same baseline approximant, so only differences between the LAL and gwsignal interfaces
            np.testing.assert_allclose(h["gwsignal"][pol], h["lal"][pol], atol=0, rtol=1e-6)


class TestTwoPolarizations(unittest.TestCase):
    """
    Compares the _2p models directly against the unmodified bilby waveform,
    for both backends and with the error on either polarization: the modified
    one has to be h * (1 + A) * exp(i * Phi), the other one must be unchanged.
    """

    def setUp(self):
        self.frequency_array = bilby.core.utils.create_frequency_series(2048, 4)
        self.parameters = dict(
            mass_1=30.0, mass_2=30.0, luminosity_distance=400.0, a_1=0.4, tilt_1=0.2,
            phi_12=1.0, a_2=0.8, tilt_2=2.7, phi_jl=2.9, theta_jn=0.3, phase=0.0,
            waveform_approximant="IMRPhenomXPHM", minimum_frequency=20.0,
        )
        self.baseline = {
            model: getattr(bilby.gw.source, f"{model}_binary_black_hole")(self.frequency_array, **self.parameters)
            for model in ("lal", "gwsignal")
        }

    def _model(self, model, kind):
        return getattr(bilby_wferrors, f"{model}_binary_black_hole_wferrors_{kind}_2p")

    def _check(self, model, h, pol, factor):
        other = "cross" if pol == "plus" else "plus"
        h0 = self.baseline[model]
        # atol=0 since strains are ~1e-22, far below the default atol
        np.testing.assert_allclose(h[pol], h0[pol] * factor, atol=0, rtol=1e-10)
        self.assertFalse(np.allclose(h[pol], h0[pol], atol=0))  # i.e. the error did something
        np.testing.assert_array_equal(h[other], h0[other])

    def _deltas(self, pol, **values):
        """Zero errors on both polarizations, except ``values`` on ``pol``."""
        deltas = {f"delta_{q}_{s}": 0.0 for q in ("amplitude", "phase") for s in ("plus", "cross")}
        deltas.update({f"delta_{q}_{pol}": v for q, v in values.items()})
        return deltas

    def test_constant_shift_absolute(self):
        """Make sure the absolute constant shift only acts on the chosen polarization."""
        for model in ("lal", "gwsignal"):
            for pol in ("plus", "cross"):
                with self.subTest(model=model, pol=pol):
                    h = self._model(model, "single_delta")(
                        self.frequency_array, **self.parameters,
                        **self._deltas(pol, amplitude=0.1, phase=0.5),
                        modification_type="constant_shift", error_in_phase="absolute",
                    )
                    self._check(model, h, pol, 1.1 * np.exp(0.5j))

    def test_constant_shift_relative(self):
        """Make sure the relative phase error scales with the phase of the chosen polarization."""
        for model in ("lal", "gwsignal"):
            for pol in ("plus", "cross"):
                with self.subTest(model=model, pol=pol):
                    h = self._model(model, "single_delta")(
                        self.frequency_array, **self.parameters,
                        **self._deltas(pol, amplitude=0.1, phase=0.05),
                        modification_type="constant_shift", error_in_phase="relative",
                    )
                    phase = np.unwrap(np.angle(self.baseline[model][pol]))
                    self._check(model, h, pol, 1.1 * np.exp(0.05j * phase))

    def test_cubic_spline_nodes(self):
        """Make sure node values end up on the right polarization, nodes and quantity."""
        n = 10
        # Different values for amplitude and phase, so that a mix-up would show
        amplitudes = 0.01 * np.arange(1, n + 1)
        phases = -0.02 * np.arange(1, n + 1)
        nodes = np.logspace(np.log10(20.0), np.log10(512.0), n)
        spline = bilby_wferrors.make_tapered_spline
        factor = (1 + spline(nodes, amplitudes)(self.frequency_array)) * np.exp(
            1j * spline(nodes, phases)(self.frequency_array))

        for model in ("lal", "gwsignal"):
            for pol in ("plus", "cross"):
                with self.subTest(model=model, pol=pol):
                    other = "cross" if pol == "plus" else "plus"
                    node_values = {f"wferror_amplitude_{pol}_{i}": amplitudes[i] for i in range(n)}
                    node_values |= {f"wferror_phase_{pol}_{i}": phases[i] for i in range(n)}
                    node_values |= {f"wferror_{q}_{other}_{i}": 0.0 for q in ("amplitude", "phase") for i in range(n)}
                    h = self._model(model, f"{n}_nodes")(
                        self.frequency_array, **self.parameters, **node_values,
                        modification_type="cubic_spline_nodes", error_in_phase="absolute",
                        n_nodes_wferror=n, maximum_frequency_wferror=512.0,
                    )
                    self._check(model, h, pol, factor)

    def test_tapered_spline(self):
        """Make sure ``make_tapered_spline`` interpolates the nodes and vanishes outside the taper."""
        nodes = np.array([100.0, 150.0, 200.0, 300.0])
        values = np.array([0.1, -0.2, 0.3, 0.05])
        spline = bilby_wferrors.make_tapered_spline(nodes, values, taper_frac=0.05)
        np.testing.assert_allclose(spline(nodes), values, atol=1e-14)
        # Taper is 5% of the span, i.e. 10 Hz on each side
        np.testing.assert_array_equal(spline(np.array([0.0, 89.0, 311.0, 1024.0])), 0.0)
        self.assertTrue(np.all(spline(np.array([95.0, 305.0])) != 0.0))


if __name__ == "__main__":
    unittest.main()
