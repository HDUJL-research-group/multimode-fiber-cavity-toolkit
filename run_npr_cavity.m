function results = run_npr_cavity(cfg)
%RUN_NPR_CAVITY Propagate a configured multimode NPR cavity on CPU.
%   RESULTS = RUN_NPR_CAVITY(CFG) takes the editable configuration from
%   NPR_CAVITY_CONFIG. The round trip includes EYDF gain, GRIN propagation,
%   output coupling, fixed vector-Jones NPR, Gaussian bandpass filtering,
%   and either SMF reinjection or a direct return splice. The EYDF uses
%   the fixed-step rate-equation gain solver.
%
%   Results include t_ps, U_OC_final and U_cavity_final (sqrt(W)),
%   EportLog_pJ, FixRes (aligned field residual), Dspec (spectral drift),
%   U_port_snapshots when requested, and rounds_completed. The first
%   round has no prior output field for the two recurrence metrics.
%   The run opens no figures or result files and restores the caller's
%   MATLAB path, current folder, and random number generator state.

    arguments
        cfg (1, 1) struct
    end
    validate_config(cfg);

    eydfDir = input_path(cfg.paths.eydf_dir, 'EYDF folder', true);
    grinDir = input_path(cfg.paths.grin_dir, 'GRIN folder', true);
    erFile = input_path(cfg.paths.er_cross_section_file, 'Er cross-section table', false);
    ybFile = input_path(cfg.paths.yb_cross_section_file, 'Yb cross-section table', false);
    smfDir = '';
    if cfg.fiber.smf_length_m > 0
        smfDir = input_path(cfg.paths.smf_dir, 'SMF folder', true);
    end

    originalPath = path;
    originalDir = pwd;
    originalRng = rng;
    restorePath = onCleanup(@() path(originalPath)); %#ok<NASGU>
    restoreDir = onCleanup(@() cd(originalDir)); %#ok<NASGU>
    restoreRng = onCleanup(@() rng(originalRng)); %#ok<NASGU>
    rng(double(cfg.seed.random_seed), 'twister');

    toolkitRoot = fileparts(mfilename('fullpath'));
    engineRoot = fullfile(toolkitRoot, 'GMMNLSE');
    exampleDir = fullfile(engineRoot, 'Examples', 'MM soliton', 'NPRfuben');
    cd(toolkitRoot);
    addpath(exampleDir, fullfile(engineRoot, 'user_helpers'), '-begin');
    assert(strcmp(which('mmsol_main'), fullfile(exampleDir, 'mmsol_main.m')), ...
        'NPR:EnginePath', 'Cannot select the bundled NPR solver.');

    bandpass = struct('type', 'bandpass', 'center_nm', cfg.filter.center_nm, ...
        'FWHM_nm', cfg.filter.amplitude_fwhm_nm, 'order', 1, ...
        'IL_dB', cfg.filter.insertion_loss_dB, 'mode_atten_dB', zeros(1, cfg.num_modes), ...
        'mode_equalize_frac', [], 'eq_eta', 0, 'auto_align', false, 'verbose', false);

    solver = struct();
    solver.paths = struct('eydf_folder', eydfDir, 'grin_folder', grinDir, ...
        'smf_folder', smfDir, 'cross_sections_folder', fileparts(erFile));
    solver.use_gpu = false;
    solver.precision = 'double';
    solver.verbose = cfg.runtime.verbose;
    solver.Nt = cfg.grid.num_samples;
    solver.time_window_ps = cfg.grid.time_window_ps;
    solver.lambda0_m = 1e-9 * cfg.grid.reference_wavelength_nm;
    solver.f0_THz = 299792.458 / cfg.grid.reference_wavelength_nm;
    solver.num_modes_want = cfg.num_modes;
    solver.maxRT = cfg.runtime.round_trips;
    solver.OC_ratio = cfg.coupler.output_fraction;
    solver.fiber = struct('eydf_L0_m', cfg.fiber.eydf_length_m, ...
        'grin_L0_m', cfg.fiber.grin_length_m, 'smf_L0_m', cfg.fiber.smf_length_m);
    solver.smf = struct('s2e_in_shift_um', double(cfg.smf.reinjection_offset_um(:).'), ...
        'log_reinject_mode_fraction', false);
    solver.gain = struct('pump_wavelength_nm', cfg.gain.pump_wavelength_nm, ...
        'copump_power_mW', 1e3 * cfg.gain.copump_power_W, ...
        'counterpump_power_mW', 1e3 * cfg.gain.counterpump_power_W, ...
        'N_total_um3', cfg.gain.ion_density_um3, 'tau_s', cfg.gain.lifetime_s, ...
        't_rep_s', cfg.gain.repetition_period_s, 'include_ASE', false, ...
        'core_diameter_um', cfg.gain.core_diameter_um, ...
        'cladding_diameter_um', cfg.gain.clad_diameter_um, ...
        'er_cross_section_file', erFile, 'yb_cross_section_file', ybFile);
    solver.npr = struct('model', 'vector_jones', ...
        'phi_at_ref', cfg.npr.hwp_angle_rad, ...
        'qwp1_angle', cfg.npr.qwp1_angle_rad, 'qwp2_angle', cfg.npr.qwp2_angle_rad, ...
        'analyzer_angle', cfg.npr.analyzer_angle_rad, ...
        'static_phase_bias', cfg.npr.static_phase_bias_rad, ...
        'phi_nl_ref', cfg.npr.nonlinear_phase_rad, 'xpm_weight', cfg.npr.xpm_weight, ...
        'input_azimuth', mode_values(cfg.npr.input_azimuth_rad, cfg.num_modes, 'input_azimuth_rad'), ...
        'input_ellipticity', mode_values(cfg.npr.input_ellipticity_rad, cfg.num_modes, 'input_ellipticity_rad'), ...
        'mode_phase_bias', mode_values(cfg.npr.mode_phase_bias_rad, cfg.num_modes, 'mode_phase_bias_rad'), ...
        'Tmin', cfg.npr.min_transmission, 'Tmax', cfg.npr.max_transmission, ...
        'control', struct('enabled', false));
    solver.filter = struct('enabled', cfg.filter.enabled, 'warm', bandpass, 'run', bandpass, ...
        'transition', struct('enabled', false));
    solver.tfwhm_ps = cfg.seed.fwhm_ps;
    solver.E_nJ = cfg.seed.energy_nJ;
    solver.init = struct('field', initial_field(cfg));
    solver.warm = struct('enable_seed', false, 'N_warm', 0);
    solver.plot = struct('auto_plot', false);
    solver.save = struct('enabled', false);
    solver.runtime = struct('mode', 'full_run', 'eydf_gain_route', 'fixed_rategain', ...
        'disable_convergence_stop', true, 'enable_early_stop', false, ...
        'record_node_fields', false, 'output_snapshot_stride', cfg.runtime.output_snapshot_stride);

    results = mmsol_main(solver);
    assert(results.rounds_completed == cfg.runtime.round_trips, ...
        'NPR:IncompleteRun', 'The requested round trips did not finish.');
    recorded = ~cellfun(@isempty, results.U_port_snapshots);
    results.U_port_snapshots = results.U_port_snapshots(recorded);
    results.U_port_snapshot_rt = results.U_port_snapshot_rt(recorded);
end

function validate_config(cfg)
    scalar(cfg.num_modes, {'integer', '>=', 2}, 'num_modes');
    scalar(cfg.grid.num_samples, {'integer', 'even', '>=', 16}, 'grid.num_samples');
    scalar(cfg.grid.time_window_ps, {'positive'}, 'grid.time_window_ps');
    scalar(cfg.grid.reference_wavelength_nm, {'positive'}, 'grid.reference_wavelength_nm');
    assert(cfg.grid.num_samples / (2 * cfg.grid.time_window_ps) < 299792.458 / cfg.grid.reference_wavelength_nm, ...
        'NPR:FrequencyGrid', 'The time grid must keep the simulated absolute frequencies positive.');
    scalar(cfg.fiber.eydf_length_m, {'positive'}, 'fiber.eydf_length_m');
    scalar(cfg.fiber.grin_length_m, {'positive'}, 'fiber.grin_length_m');
    scalar(cfg.fiber.smf_length_m, {'nonnegative'}, 'fiber.smf_length_m');
    validateattributes(cfg.smf.reinjection_offset_um, {'numeric'}, ...
        {'vector', 'numel', 2, 'real', 'finite'}, mfilename, 'smf.reinjection_offset_um');
    scalar(cfg.runtime.round_trips, {'integer', 'positive'}, 'runtime.round_trips');
    scalar(cfg.runtime.output_snapshot_stride, {'integer', 'nonnegative'}, 'runtime.output_snapshot_stride');
    validateattributes(cfg.runtime.verbose, {'logical'}, {'scalar'}, mfilename, 'runtime.verbose');
    validateattributes(cfg.filter.enabled, {'logical'}, {'scalar'}, mfilename, 'filter.enabled');
    scalar(cfg.filter.center_nm, {'positive'}, 'filter.center_nm');
    scalar(cfg.filter.amplitude_fwhm_nm, {'positive'}, 'filter.amplitude_fwhm_nm');
    scalar(cfg.filter.insertion_loss_dB, {'nonnegative'}, 'filter.insertion_loss_dB');
    scalar(cfg.coupler.output_fraction, {'>', 0, '<', 1}, 'coupler.output_fraction');
    scalar(cfg.gain.pump_wavelength_nm, {'positive'}, 'gain.pump_wavelength_nm');
    scalar(cfg.gain.copump_power_W, {'nonnegative'}, 'gain.copump_power_W');
    scalar(cfg.gain.counterpump_power_W, {'nonnegative'}, 'gain.counterpump_power_W');
    scalar(cfg.gain.ion_density_um3, {'positive'}, 'gain.ion_density_um3');
    scalar(cfg.gain.lifetime_s, {'positive'}, 'gain.lifetime_s');
    scalar(cfg.gain.repetition_period_s, {'positive'}, 'gain.repetition_period_s');
    scalar(cfg.gain.core_diameter_um, {'positive'}, 'gain.core_diameter_um');
    scalar(cfg.gain.clad_diameter_um, {'>', cfg.gain.core_diameter_um}, 'gain.clad_diameter_um');
    scalar(cfg.seed.energy_nJ, {'positive'}, 'seed.energy_nJ');
    scalar(cfg.seed.fwhm_ps, {'positive'}, 'seed.fwhm_ps');
    scalar(cfg.seed.higher_order_fraction, {'>=', 0, '<=', 1}, 'seed.higher_order_fraction');
    scalar(cfg.seed.random_seed, {'integer', 'nonnegative', '<=', 2^32-1}, 'seed.random_seed');
    for name = ["hwp_angle_rad", "qwp1_angle_rad", "qwp2_angle_rad", ...
                "analyzer_angle_rad", "static_phase_bias_rad", "nonlinear_phase_rad"]
        scalar(cfg.npr.(name), {}, "npr." + name);
    end
    scalar(cfg.npr.xpm_weight, {'nonnegative'}, 'npr.xpm_weight');
    scalar(cfg.npr.min_transmission, {'>=', 0, '<=', 1}, 'npr.min_transmission');
    scalar(cfg.npr.max_transmission, {'>=', cfg.npr.min_transmission, '<=', 1}, 'npr.max_transmission');
end

function scalar(value, constraints, name)
    validateattributes(value, {'numeric'}, [{'scalar', 'real', 'finite'}, constraints], ...
        'run_npr_cavity', name);
end

function values = mode_values(value, numModes, name)
    validateattributes(value, {'numeric'}, {'vector', 'real', 'finite', 'nonempty'}, ...
        'run_npr_cavity', name);
    assert(isscalar(value) || numel(value) == numModes, 'NPR:ModeParameterSize', ...
        '%s requires a scalar or %d mode values.', name, numModes);
    values = double(value(:).');
    if isscalar(values)
        values = repmat(values, 1, numModes);
    end
end

function field = initial_field(cfg)
    field = cfg.seed.field;
    if ~isempty(field)
        validateattributes(field, {'single', 'double'}, ...
            {'size', [cfg.grid.num_samples cfg.num_modes], 'finite', 'nonsparse'}, ...
            'run_npr_cavity', 'seed.field');
        assert(any(field(:) ~= 0), 'NPR:ZeroSeed', 'seed.field must contain a nonzero field.');
        return;
    end

    fraction = cfg.seed.higher_order_fraction;
    coefficients = [1, zeros(1, cfg.num_modes - 1)];
    if fraction > 0
        coefficients(1) = sqrt(1 - fraction);
        coefficients(2:end) = sqrt(fraction / (cfg.num_modes - 1)) ...
            .* exp(2i * pi * rand(1, cfg.num_modes - 1));
    end
    seed = build_MMsech(cfg.seed.fwhm_ps, cfg.grid.time_window_ps, cfg.seed.energy_nJ, ...
        cfg.num_modes, cfg.grid.num_samples, {'ifft', 0}, coefficients);
    field = seed.fields;
end

function absolute = input_path(input, label, directoryExpected)
    validText = ischar(input) && isrow(input) ...
        || isstring(input) && isscalar(input) && ~ismissing(input);
    assert(validText, 'NPR:InvalidAssetPath', '%s must be a text path.', label);
    input = char(input);
    if directoryExpected
        exists = isfolder(input);
    else
        exists = isfile(input);
    end
    assert(exists, 'NPR:MissingAsset', '%s does not exist: %s', label, input);
    [ok, attributes] = fileattrib(input);
    assert(ok && isscalar(attributes), 'NPR:InvalidAssetPath', ...
        'Could not resolve %s: %s', label, input);
    absolute = attributes.Name;
end
