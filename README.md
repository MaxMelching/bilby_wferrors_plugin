# bilby_wferrors

[![tests](https://github.com/MaxMelching/bilby_wferrors_plugin/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MaxMelching/bilby_wferrors_plugin/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/bilby-wferrors)](https://pypi.org/project/bilby-wferrors/)
[![Python versions](https://img.shields.io/pypi/pyversions/bilby-wferrors)](https://pypi.org/project/bilby-wferrors/)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](https://github.com/MaxMelching/bilby_wferrors_plugin/blob/main/LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2502.17400-b31b1b)](https://arxiv.org/abs/2502.17400)

bilby source models with waveform errors, i.e. errors in amplitude and phase of
a waveform model. We modify each polarization as $h \to h \, (1 + \delta A) \, e^{i \delta\Phi}$,
where $\delta A$ and $\delta\Phi$ are either constant or cubic splines in
frequency. The phase error is either absolute (as above) or relative to the
phase $\Phi$ of the waveform, i.e. $e^{i \, \delta\Phi \, \Phi}$. The parametrizations are described in
[arXiv:2502.17400](https://arxiv.org/abs/2502.17400). The same is available for
PyCBC in [pycbc_wferrors_plugin](https://github.com/gwastro/pycbc_wferrors_plugin).

## Installation

```bash
pip install bilby-wferrors
```
or, for the latest version,
```bash
pip install git+https://github.com/MaxMelching/bilby_wferrors_plugin.git
```

## Usage with bilby_pipe

Put the source model and the conversion functions in your config, e.g.
```ini
frequency-domain-source-model = bilby_wferrors.lal_binary_black_hole_wferrors_10_nodes
conversion-function = bilby_wferrors.convert_to_lal_binary_black_hole_parameters_wferrors
generation-function = bilby_wferrors.generate_all_bbh_parameters_wferrors
waveform-arguments-dict = {error_in_phase: relative, maximum_frequency_wferror: 512}
```
and priors for the error parameters in your prior file, e.g.
```
wferror_amplitude_0 = Gaussian(mu=0, sigma=0.1)
wferror_phase_0 = Gaussian(mu=0, sigma=0.1)
...
```
The conversion and generation functions are needed since bilby treats
`delta_phase` as a reparametrization of `phase` (i.e. it would overwrite
`phase`).

## Models

There are models based on bilby's `lal_binary_black_hole` and
`gwsignal_binary_black_hole`, with the same names apart from the prefix
(`lal_`/`gwsignal_`). All other waveform arguments are passed on to these, see
their docstrings.

| Model | Sampled error parameters |
|---|---|
| `lal_binary_black_hole_wferrors` | none (fixed errors, see below) |
| `lal_binary_black_hole_wferrors_single_delta` | `delta_amplitude`, `delta_phase` |
| `lal_binary_black_hole_wferrors_single_delta_2p` | `delta_amplitude_plus`, `delta_phase_plus`, `delta_amplitude_cross`, `delta_phase_cross` |
| `lal_binary_black_hole_wferrors_<n>_nodes` | `wferror_amplitude_<i>`, `wferror_phase_<i>` for `i = 0, ..., n - 1` |
| `lal_binary_black_hole_wferrors_<n>_nodes_2p` | `wferror_amplitude_plus_<i>`, `wferror_phase_plus_<i>`, `wferror_amplitude_cross_<i>`, `wferror_phase_cross_<i>` |

The `_2p` models have separate errors for plus and cross polarization, the
others apply the same error to both.

`<n>` can be any positive integer. Since bilby only passes the parameters in a
model's signature, each `n` needs its own function; we make them on first
access (e.g. by bilby_pipe or when unpickling). Hence, they do not show up in
`dir(bilby_wferrors)` or in tab completion.

## Waveform arguments

- `error_in_phase` (required): `absolute` (`delta_phase` is the phase error in rad) or
  `relative` (the phase error is `delta_phase` times the phase of the
  waveform).
- `minimum_frequency_wferror`, `maximum_frequency_wferror`: frequencies of the
  first and last node, the others are log-spaced in between. If not given,
  `minimum_frequency_wferror` is `minimum_frequency`. The splines go to zero
  smoothly over 5% of this range on either side.

The models set `modification_type` (`constant_shift` or `cubic_spline_nodes`),
`n_nodes_wferror` and `two_polarizations` themselves; giving different values
raises an error.

## Fixed errors

`lal_binary_black_hole_wferrors` and `gwsignal_binary_black_hole_wferrors`
sample no error parameters; everything is taken from the waveform arguments
instead. This is useful for injecting a known waveform error. Besides the
modification types above, it supports `cubic_spline` with errors at arbitrary
frequencies, e.g.
```ini
waveform-arguments-dict = {modification_type: cubic_spline, error_in_phase: absolute, nodal_points: [20, 100, 500], delta_amplitude: [0.1, -0.1, 0.05], delta_phase: [0.2, 0.0, -0.2]}
```
Set `two_polarizations: True` and use the `_plus`/`_cross` names for separate
errors on both polarizations.
