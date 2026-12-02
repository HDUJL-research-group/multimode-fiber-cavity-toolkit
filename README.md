# Multimode Fiber Cavity Toolkit

Simulate how transverse modes evolve over successive round trips in a fiber laser. Supply your own fiber data to compare how gain, coupling, nonlinear polarization rotation (NPR), and spectral feedback affect the circulating pulse.

The cavity runs from the multimode Er/Yb gain fiber through a passive multimode fiber, the output coupler, a vector Jones NPR element, and an optional spectral filter. Use a single-mode return fiber or a direct splice back to the gain fiber.

## Run the example

Open MATLAB in the toolkit folder and run the example.

```matlab
addpath(pwd, fullfile(pwd, 'examples'))
result = minimal_example();
```

The example runs two CPU round trips with synthetic inputs and requires no data downloads. The toolkit was tested on MATLAB R2024b.

## Use your own fiber data

```matlab
cfg = npr_cavity_config('data/gain_fiber', 'data/passive_fiber', ...
    'data/return_fiber', 'data/er.csv', 'data/yb.csv');
cfg.num_modes = 3;
cfg.runtime.round_trips = 40;
cfg.filter.center_nm = 1550;
cfg.filter.amplitude_fwhm_nm = 12;
result = run_npr_cavity(cfg);

plot(result.t_ps, sum(abs(result.U_OC_final).^2, 2))
xlabel('Time (ps)')
ylabel('Output power (W)')
```

Pass `[]` as the third argument for a direct passive-to-gain splice. Set `cfg.filter.enabled = false` to bypass the spectral filter. Set `cfg.seed.field` to a complex field of size `num_samples × num_modes` in √W to supply your own input pulse. See `help npr_cavity_config` for the full settings and units. The filter width is specified at half maximum of the **amplitude** transfer. For a first-order Gaussian, the intensity FWHM near the filter center is approximately the specified width divided by `sqrt(2)`.

These inputs define the fibers and gain material.

| Input | Required contents |
| --- | --- |
| Gain, passive, and return fiber folders | `betas*.mat` with Taylor coefficients β₀, β₁, β₂, … in rows (psⁿ/m for order n) and modes in columns. `S_tensors_<N>modes*.mat` with the overlap tensor `SR` or `S` in m⁻². One `mode<K>wavelength*.mat` per mode with a transverse coordinate vector `x` in µm and mode profile `phi`. Include the requested number of modes (at least two) for both multimode fibers and mode 1 for the return fiber. |
| Er and Yb cross sections | Comma-separated wavelength, absorption, and emission. Use metres or nanometres for wavelength and square metres for cross sections. Cover the signal grid and 1530 nm with the Er table, and the pump wavelength with the Yb table. |

The solver returns complex fields at the output coupler and at reinjection in `U_OC_final` and `U_cavity_final`. Read `EportLog_pJ` for output energy, `FracLog` for modal energy fractions, and `FixRes` for the round-trip field residual after a common time shift and phase alignment. The call returns results in memory.

[Attribution and license](NOTICE.md)
