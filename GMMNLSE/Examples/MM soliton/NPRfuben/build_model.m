function [project, model] = build_model(project)
%BUILD_MODEL Load static assets and build reusable cavity/model data.

    [fiber_gain, infoE] = load_fiber_from_folder(project.paths.eydf_folder, project.num_modes_want);
    [fiber_grin, infoG] = load_fiber_from_folder(project.paths.grin_folder, project.num_modes_want);

    fiber_gain = normalize_fiber_config(fiber_gain, 2, project.fiber.eydf_L0_m, false);
    fiber_grin = normalize_fiber_config(fiber_grin, 0, project.fiber.grin_L0_m, true);

    if project.verbose
        print_fiber_info('EYDF', infoE);
        print_fiber_info('GRIN', infoG);
    end

    Mused = project.num_modes_want;
    project.num_modes_used = Mused;

    project.filter.warm.mode_atten_dB = fit_length( ...
        project.filter.warm.mode_atten_dB, Mused, project.filter.warm.mode_atten_dB(end));
    project.filter.run.mode_atten_dB = fit_length( ...
        project.filter.run.mode_atten_dB, Mused, project.filter.run.mode_atten_dB(end));
    project.filter.run.mode_equalize_frac = normalize_fraction_vector( ...
        project.filter.run.mode_equalize_frac, Mused);

    prec = normalize_precision_local(project);
    propVerbose = false;
    if isfield(project, 'runtime') && isfield(project.runtime, 'propagator_verbose')
        propVerbose = logical(project.runtime.propagator_verbose);
    end

    simBase = struct( ...
        'lambda0', project.lambda0_m, ...
        'f0', project.f0_THz, ...
        'scalar', true, ...
        'gpu_yes', resolve_gpu_flag(project.use_gpu), ...
        'precision', prec, ...
        'pulse_centering', true, ...
        'progress_bar', false, ...
        'propagator_verbose', propVerbose, ...
        'safe_mode', false, ...
        'Raman_model', 0, ...
        'save_period', project.save_period_m, ...
        'gain_model', 2, ...
        'midx', 1:Mused);

    simGainReq = simBase;
    simGainReq.gain_model = 2;
    [~, sim_gain0] = load_default_GMMNLSE_propagate(fiber_gain, simGainReq, 'multimode');
    sim_gain0 = sanitize_sim_defaults(sim_gain0, simGainReq, Mused);
    sim_gain0.f0 = project.f0_THz;

    simGrinReq = simBase;
    simGrinReq.gain_model = 0;
    [~, sim_grin0] = load_default_GMMNLSE_propagate(fiber_grin, simGrinReq, 'multimode');
    sim_grin0 = sanitize_sim_defaults(sim_grin0, simGrinReq, Mused);
    sim_grin0.f0 = project.f0_THz;
    sim_grin0.gain_model = 0;

    [T_E2G, T_G2E, metr] = build_splice_matrix( ...
        project.paths.eydf_folder, project.paths.grin_folder, Mused);
    if project.verbose
        fprintf('Splice quality: sv(min/med/max) = [%.3f %.3f %.3f], cond=%.2g\n', ...
            min(metr.sv), median(metr.sv), max(metr.sv), metr.cond);
    end

    smf = struct('enabled', false);
    if local_smf_enabled(project)
        smfCfg = local_get_smf_projection_cfg(project);
        [project.paths.smf_folder, smf.note] = resolve_smf_folder_local(project.paths);
        [fiber_smf, infoS] = load_fiber_from_folder(project.paths.smf_folder, 1);
        fiber_smf = normalize_fiber_config(fiber_smf, 0, project.fiber.smf_L0_m, true);

        simSmfReq = simBase;
        simSmfReq.gain_model = 0;
        simSmfReq.midx = 1;
        [~, sim_smf0] = load_default_GMMNLSE_propagate(fiber_smf, simSmfReq, 'single_mode');
        sim_smf0 = sanitize_sim_defaults(sim_smf0, simSmfReq, 1);
        sim_smf0.f0 = project.f0_THz;
        sim_smf0.gain_model = 0;

        [T_G2S, metr_G2S] = build_projection_matrix( ...
            project.paths.grin_folder, project.paths.smf_folder, Mused, 1, ...
            'in_shift_um', smfCfg.g2s_in_shift_um, ...
            'out_shift_um', smfCfg.g2s_out_shift_um);
        [T_S2E, metr_S2E] = build_projection_matrix( ...
            project.paths.smf_folder, project.paths.eydf_folder, 1, Mused, ...
            'in_shift_um', smfCfg.s2e_in_shift_um, ...
            'out_shift_um', smfCfg.s2e_out_shift_um);
        reinjectFrac = local_normalize_power(abs(T_S2E(1,:)).^2);

        if project.verbose
            print_fiber_info('SMF', infoS);
            fprintf('SMF coupling (G->S): max|T|=%.3f | input-power capture avg=%.3f\n', ...
                metr_G2S.max_abs, mean(metr_G2S.in_to_out_power));
            fprintf('SMF coupling (S->E): max|T|=%.3f | output-mode norm avg=%.3f\n', ...
                metr_S2E.max_abs, mean(metr_S2E.out_mode_norm));
            fprintf('SMF -> EYDF reinjection fractions: %s\n', local_format_fraction_line(reinjectFrac));
            fprintf('SMF launch offsets [um]: G->S in=[%.2f %.2f], S->E in=[%.2f %.2f]\n', ...
                smfCfg.g2s_in_shift_um(1), smfCfg.g2s_in_shift_um(2), ...
                smfCfg.s2e_in_shift_um(1), smfCfg.s2e_in_shift_um(2));
            fprintf('SMF path: L=%.3f m | mode folder=%s | note=%s\n', ...
                project.fiber.smf_L0_m, project.paths.smf_folder, smf.note);
        end

        smf.enabled = true;
        smf.fiber = fiber_smf;
        smf.info = infoS;
        smf.sim0 = sim_smf0;
        smf.T_G2S = T_G2S;
        smf.T_S2E = T_S2E;
        smf.metrics_G2S = metr_G2S;
        smf.metrics_S2E = metr_S2E;
        smf.projection_cfg = smfCfg;
        smf.reinject_mode_fraction = reinjectFrac;
    end

    gain_rate_eqn = build_gain_EYDF_struct_dc_local( ...
        project.paths.eydf_folder, project.paths.cross_sections_folder, project.Nt, ...
        project.time_window_ps / project.Nt, sim_gain0.f0, Mused, ...
        'pump_wavelength_nm',   project.gain.pump_wavelength_nm, ...
        'copump_power_mW',      project.gain.copump_power_mW, ...
        'counterpump_power_mW', project.gain.counterpump_power_mW, ...
        'N_total_um3',          project.gain.N_total_um3, ...
        'tau_s',                project.gain.tau_s, ...
        't_rep_s',              project.gain.t_rep_s, ...
        'core_diameter_um',     project.gain.core_diameter_um, ...
        'cladding_diameter_um', project.gain.cladding_diameter_um, ...
        'er_cross_section_file', project.gain.er_cross_section_file, ...
        'yb_cross_section_file', project.gain.yb_cross_section_file, ...
        'include_ASE',          false);

    if sim_gain0.gpu_yes && isfield(gain_rate_eqn,'cross_sections') && isstruct(gain_rate_eqn.cross_sections)
        gain_rate_eqn.cross_sections = structfun( ...
            @(x) gpuArray(cast(x, sim_gain0.precision)), ...
            gain_rate_eqn.cross_sections, 'UniformOutput', false);
    end
    if project.verbose && isfield(gain_rate_eqn, 'pump_model')
        fprintf('Pump model: %s\n', gain_rate_eqn.pump_model);
    end

    cfgConv = cfg_filtered_defaults();
    cfgConv.maxRT = project.maxRT;
    cfgConv.verbose = project.verbose;
    if isfield(project, 'conv') && isstruct(project.conv)
        cfgConv = merge_struct_local(cfgConv, project.conv);
    end

    model = struct();
    model.fiber_gain = fiber_gain;
    model.fiber_grin = fiber_grin;
    model.infoE = infoE;
    model.infoG = infoG;

    model.sim0 = sim_gain0;
    model.sim_gain0 = sim_gain0;
    model.sim_grin0 = sim_grin0;
    model.smf = smf;

    model.splice = struct('T_E2G', T_E2G, 'T_G2E', T_G2E, 'metrics', metr);
    model.gain_rate_eqn = gain_rate_eqn;
    model.cfgConv = cfgConv;
    model.center_E_th_pJ = cfgConv.center_energy_threshold_J * 1e12;
end

function tf = local_smf_enabled(project)
    tf = isfield(project, 'fiber') && isstruct(project.fiber) && ...
        isfield(project.fiber, 'smf_L0_m') && ~isempty(project.fiber.smf_L0_m) && ...
        isfinite(project.fiber.smf_L0_m) && project.fiber.smf_L0_m > 0;
end

function [folder, note] = resolve_smf_folder_local(paths)
    folder = '';
    note = 'explicit';

    if isfield(paths, 'smf_folder') && isfolder(paths.smf_folder)
        folder = paths.smf_folder;
        return;
    end

    if isfield(paths, 'eydf_folder') && isfolder(paths.eydf_folder)
        folder = paths.eydf_folder;
        note = 'using EYDF LP01 as SMF proxy';
        return;
    end

    error('Unable to resolve a valid smf_folder or SMF proxy folder.');
end

function prec = normalize_precision_local(project)
    prec = 'single';
    if isfield(project, 'precision') && ~isempty(project.precision)
        prec = lower(char(string(project.precision)));
    end
    if ~ismember(prec, {'single','double'})
        prec = 'single';
    end
end

function smfCfg = local_get_smf_projection_cfg(project)
    smfCfg = struct( ...
        'g2s_in_shift_um', [0 0], ...
        'g2s_out_shift_um', [0 0], ...
        's2e_in_shift_um', [0 0], ...
        's2e_out_shift_um', [0 0], ...
        'log_reinject_mode_fraction', true);

    if isfield(project, 'smf') && isstruct(project.smf)
        smfCfg = merge_struct_local(smfCfg, project.smf);
    end

    smfCfg.g2s_in_shift_um = local_vec2(smfCfg.g2s_in_shift_um);
    smfCfg.g2s_out_shift_um = local_vec2(smfCfg.g2s_out_shift_um);
    smfCfg.s2e_in_shift_um = local_vec2(smfCfg.s2e_in_shift_um);
    smfCfg.s2e_out_shift_um = local_vec2(smfCfg.s2e_out_shift_um);
end

function v = local_vec2(v)
    v = double(v(:).');
    if isempty(v)
        v = [0 0];
    elseif numel(v) == 1
        v = [v 0];
    else
        v = v(1:2);
    end
end

function frac = local_normalize_power(p)
    p = double(p(:)).';
    ps = sum(p);
    if isfinite(ps) && ps > 0
        frac = p / ps;
    else
        frac = nan(size(p));
    end
end

function s = local_format_fraction_line(frac)
    if isempty(frac)
        s = '[]';
        return;
    end

    pieces = cell(1, numel(frac));
    for k = 1:numel(frac)
        pieces{k} = sprintf('m%d=%.2f%%', k, 100 * frac(k));
    end
    s = strjoin(pieces, ', ');
end

function A = merge_struct_local(A, B)
    f = fieldnames(B);
    for k = 1:numel(f)
        key = f{k};
        if isstruct(B.(key))
            if ~isfield(A, key) || ~isstruct(A.(key))
                A.(key) = struct();
            end
            A.(key) = merge_struct_local(A.(key), B.(key));
        else
            A.(key) = B.(key);
        end
    end
end
