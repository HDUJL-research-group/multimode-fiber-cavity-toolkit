function cfg = npr_cavity_config(eydfDir, grinDir, smfDir, erCrossSectionFile, ybCrossSectionFile)
%NPR_CAVITY_CONFIG Create editable parameters for a multimode NPR cavity.
%   CFG = NPR_CAVITY_CONFIG(EYDFDIR, GRINDIR, SMFDIR, ERFILE, YBFILE)
%   uses user-supplied fiber asset folders and Er/Yb cross-section tables.
%   Set SMFDIR to '' or [] to use direct GRIN-to-EYDF return. Relative
%   input paths are resolved at the start of RUN_NPR_CAVITY.
%
%   Fiber lengths are in m. Set smf_length_m to 0 to bypass the SMF.
%   The SMF reinjection offset [x y] is in um.
%   The grid uses an even sample count, a time window in ps, and a
%   reference wavelength in nm. Match the wavelength to the fiber assets.
%   num_modes is at least two, with that many modes in both multimode
%   fiber asset folders.
%   Gain uses pump power in W, core/clad diameters in um, ion density
%   in um^-3, and times in s.
%   Filter amplitude_fwhm_nm is the Gaussian amplitude FWHM parameter.
%   insertion_loss_dB is the peak power insertion loss.
%   Coupler output_fraction and the NPR transmission limits are power
%   fractions. NPR angles and phase biases are in radians. Each input
%   polarization or mode phase parameter accepts a scalar or one value
%   per mode, in the same order as the fiber data.
%   The analytic sech seed uses total energy in nJ and intensity FWHM in
%   ps. higher_order_fraction divides that fraction of the energy equally
%   among modes 2:end. Set seed.field to a complex time-domain field of
%   size [grid.num_samples, num_modes] in sqrt(W) to replace that seed.
%   runtime.output_snapshot_stride = 0 disables complex output snapshots.

    narginchk(5, 5);
    hasSmf = ~isempty(smfDir) && strlength(string(smfDir)) > 0;
    cfg.paths = struct('eydf_dir', eydfDir, 'grin_dir', grinDir, ...
        'smf_dir', smfDir, 'er_cross_section_file', erCrossSectionFile, ...
        'yb_cross_section_file', ybCrossSectionFile);
    cfg.num_modes = 2;
    cfg.fiber = struct('eydf_length_m', 1, 'grin_length_m', 1, ...
        'smf_length_m', 0.2 * hasSmf);
    cfg.grid = struct('num_samples', 1024, 'time_window_ps', 80, ...
        'reference_wavelength_nm', 1550);
    cfg.gain = struct('pump_wavelength_nm', 976, 'copump_power_W', 3, ...
        'counterpump_power_W', 0, 'ion_density_um3', 8e6, ...
        'lifetime_s', 8e-3, 'repetition_period_s', 50e-9, ...
        'core_diameter_um', 10, 'clad_diameter_um', 125);
    cfg.filter = struct('enabled', true, 'center_nm', 1550, ...
        'amplitude_fwhm_nm', 20, 'insertion_loss_dB', 0);
    cfg.coupler = struct('output_fraction', 0.2);
    cfg.smf = struct('reinjection_offset_um', [0 0]);
    cfg.npr = struct('hwp_angle_rad', pi/8, 'qwp1_angle_rad', pi/8, ...
        'qwp2_angle_rad', -pi/9, 'analyzer_angle_rad', 0, ...
        'input_azimuth_rad', pi/10, 'input_ellipticity_rad', 0, ...
        'mode_phase_bias_rad', 0, 'static_phase_bias_rad', pi/6, ...
        'nonlinear_phase_rad', pi/2, 'xpm_weight', 0.5, ...
        'min_transmission', 0.1, 'max_transmission', 0.98);
    cfg.seed = struct('energy_nJ', 0.1, 'fwhm_ps', 2, ...
        'higher_order_fraction', 0, 'random_seed', 1, 'field', []);
    cfg.runtime = struct('round_trips', 20, 'output_snapshot_stride', 1, ...
        'verbose', false);
end
