function project = default_project_config(userCfg)
%DEFAULT_PROJECT_CONFIG Default configuration for rebuilt MM soliton code.
%
% 运行模式：
%   project.runtime.mode = 'fast_debug'
%   project.runtime.mode = 'full_run'
%   project.runtime.mode = 'plot_ready'
%
% 关键修复：
%   1) 外部传入的 runtime.mode 现在会真正生效
%   2) 新增 precision 默认项并贯穿后续 build_model
%   3) 新增滤波 warm->run 渐变配置，减小硬切换导致的 breathing

    if nargin < 1 || isempty(userCfg)
        userCfg = struct();
    end

    project = struct();

    % ---------------- Base defaults ----------------
    project.lambda0_m = 1550e-9;
    project.f0_THz = 299792.458 / 1550;
    project.use_gpu = false;
    project.verbose = true;
    project.precision = 'single';
    project.save_period_m = 0.05;

    project.Nt = 2^11;
    project.time_window_ps = 80;
    project.tfwhm_ps = 2;
    project.E_nJ = 0.1;

    project.num_modes_want = 5;
    project.maxRT = 20;
    project.node_record = struct( ...
        'output_record_source', 'field');
    project.OC_ratio = 0.8;
    project.spectrum_compare_range_nm = [1500 1600];

    project.fiber = struct( ...
        'eydf_L0_m', 1.0, ...
        'grin_L0_m', 2.0, ...
        'smf_L0_m', 1.0);

    project.gain = struct( ...
        'pump_wavelength_nm', 976, ...
        'copump_power_mW', 7000, ...
        'counterpump_power_mW', 0, ...
        'N_total_um3', 8e6, ...
        'tau_s', 8e-3, ...
        't_rep_s', 50e-9, ...
        'core_diameter_um', 10, ...
        'cladding_diameter_um', 125, ...
        'er_cross_section_file', '', ...
        'yb_cross_section_file', '');

    project.warm = struct( ...
        'enable_seed', true, ...
        'N_warm', 40, ...
        'frac_seed', 0.01);

    project.init = struct( ...
        'field', [], ...
        'restart_file', '', ...
        'restart_field_name', 'U_cavity_final', ...
        'seed_hom_frac', 0.0, ...
        'seed_base_mode', 1, ...
        'seed_random_phase', true, ...
        'seed_preserve_total_energy', true);

    project.npr = struct( ...
        'model', 'scalar_cosine', ...
        'Tmin', 0.25, ...
        'Tmax', 0.95, ...
        'q_percent', 99.4, ...
        'phi_at_ref', pi, ...
        'per_mode', false, ...
        'verbose', false);

    project.filter = struct();
    project.filter.enabled = true;
    project.filter.warm = struct( ...
        'type', 'bandpass', ...
        'center_nm', 1550, ...
        'FWHM_nm', 30, ...
        'order', 1, ...
        'IL_dB', 0.0, ...
        'mode_atten_dB', [1 3.5 3.5 4 5], ...
        'verbose', true, ...
        'mode_equalize_frac', [], ...
        'eq_eta', 0.0, ...
        'mode_maxAtten_dB', 8, ...
        'auto_align', true);

    project.filter.run = struct( ...
        'type', 'bandpass', ...
        'center_nm', 1550, ...
        'FWHM_nm', 12, ...
        'order', 1, ...
        'IL_dB', 0.8, ...
        'mode_atten_dB', [1 4 5 5 5], ...
        'mode_equalize_frac', ones(1, project.num_modes_want) / project.num_modes_want, ...
        'eq_eta', 0.3, ...
        'mode_maxAtten_dB', 8, ...
        'verbose', true, ...
        'auto_align', false);

    project.filter.transition = struct( ...
        'enabled', true, ...
        'ramp_rt', 15, ...
        'keep_auto_align_during_ramp', true, ...
        'lock_center_after_ramp', true, ...
        'print_transition', true);

    project.plot = struct( ...
        'auto_plot', false, ...
        'RBW_nm', 0.1, ...
        'RepRate_Hz', 1);

    project.save = struct('enabled', false, 'filename', '');

    project.runtime = struct( ...
        'mode', 'fast_debug', ...
        'log_stride', 5, ...
        'save_stride', 5, ...
        'field_snapshot_stride', 0, ...
        'propagator_verbose', false, ...
        'stage_heartbeat', false, ...
        'enable_early_stop', true, ...
        'early_stop_after_rt', 10, ...
        'min_cavity_energy_pJ', 1e-4, ...
        'max_walk_rms_fs', 2e5);

    % 先读外部 mode，再按 mode 覆盖
    requestedMode = project.runtime.mode;
    if isstruct(userCfg) && isfield(userCfg, 'runtime') && isstruct(userCfg.runtime) ...
            && isfield(userCfg.runtime, 'mode') && ~isempty(userCfg.runtime.mode)
        requestedMode = char(userCfg.runtime.mode);
    end
    project.runtime.mode = requestedMode;

    switch lower(strtrim(requestedMode))
        case 'fast_debug'
            project.Nt = 1024;
            project.time_window_ps = 40;
            project.num_modes_want = 2;
            project.maxRT = 20;
            project.OC_ratio = 0.5;

            project.filter.warm.FWHM_nm = 50;
            project.filter.run.FWHM_nm  = 50;
            project.filter.run.IL_dB    = 0.0;

            project.warm.N_warm = 20;

            project.plot.auto_plot = false;
            project.save.enabled = false;

            project.runtime.log_stride = 5;
            project.runtime.save_stride = 5;
            project.runtime.field_snapshot_stride = 0;
            project.runtime.enable_early_stop = true;

        case 'full_run'
            project.Nt = 2048;
            project.time_window_ps = 80;
            project.num_modes_want = 5;
            project.maxRT = 100;
            project.OC_ratio = 0.5;

            project.filter.warm.FWHM_nm = 50;
            project.filter.run.FWHM_nm  = 35;
            project.filter.run.IL_dB    = 0.0;

            project.warm.N_warm = 30;

            project.plot.auto_plot = false;

            project.runtime.log_stride = 5;
            project.runtime.save_stride = 5;
            project.runtime.field_snapshot_stride = 0;
            project.runtime.enable_early_stop = false;

        case 'plot_ready'
            project.Nt = 2048;
            project.time_window_ps = 80;
            project.num_modes_want = 5;
            project.maxRT = 120;
            project.OC_ratio = 0.15;

            project.filter.warm.FWHM_nm = 35;
            project.filter.run.FWHM_nm  = 20;
            project.filter.run.IL_dB    = 0.0;

            project.warm.N_warm = 30;

            project.plot.auto_plot = false;

            project.runtime.log_stride = 1;
            project.runtime.save_stride = 10;
            project.runtime.field_snapshot_stride = 0;
            project.runtime.enable_early_stop = false;

        otherwise
            error('Unknown runtime mode: %s', requestedMode);
    end

    project.filter.run.mode_equalize_frac = ...
        ones(1, project.num_modes_want) / project.num_modes_want;

    % 最后应用外部覆盖
    if isstruct(userCfg) && ~isempty(fieldnames(userCfg))
        project = merge_struct_recursive(project, userCfg);
    end
    project.paths = resolve_project_paths_from_cfg(userCfg, mfilename('fullpath'));
    project = set_node_axis_local(project, userCfg);

    % 收尾一致性
    project.precision = normalize_precision_local(project.precision);
    project.filter.run.mode_equalize_frac = ...
        normalize_fraction_vector(project.filter.run.mode_equalize_frac, project.num_modes_want);
end

function project = set_node_axis_local(project, userCfg)
    afterEYDF = project.fiber.eydf_L0_m;
    afterGRIN = afterEYDF + project.fiber.grin_L0_m;
    positions = [0; afterEYDF; repmat(afterGRIN, 4, 1)];
    labels = {'Start', 'After EYDF', 'After GRIN', 'After OC', 'After NPR', 'After Filter'};
    if isfinite(project.fiber.smf_L0_m) && project.fiber.smf_L0_m > 0
        afterSMF = afterGRIN + project.fiber.smf_L0_m;
        positions = [positions; afterSMF; afterSMF];
        labels = [labels, {'After SMF', 'After S2E'}];
    else
        positions = [positions; afterGRIN];
        labels = [labels, {'After G2E'}];
    end
    if ~isfield(userCfg, 'Znodes_m')
        project.Znodes_m = positions;
    end
    if ~isfield(userCfg, 'Znode_labels')
        project.Znode_labels = labels;
    end
    assert(numel(project.Znodes_m) == numel(labels) && numel(project.Znode_labels) == numel(labels), ...
        'NPR:InvalidNodeAxis', 'Provide one node position and label for each recorded node.');
end

function A = merge_struct_recursive(A, B)
    f = fieldnames(B);
    for k = 1:numel(f)
        key = f{k};
        if isstruct(B.(key))
            if ~isfield(A, key) || ~isstruct(A.(key))
                A.(key) = struct();
            end
            A.(key) = merge_struct_recursive(A.(key), B.(key));
        else
            A.(key) = B.(key);
        end
    end
end

function p = normalize_precision_local(p)
    if ~(ischar(p) || (isstring(p) && isscalar(p)))
        p = 'single';
        return;
    end
    p = lower(char(string(p)));
    if ~ismember(p, {'single','double'})
        p = 'single';
    end
end
