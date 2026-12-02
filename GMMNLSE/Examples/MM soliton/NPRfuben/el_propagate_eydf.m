function state = el_propagate_eydf(state, model, project)
%EL_PROPAGATE_EYDF EYDF segment propagation.
%
% Current paper workflow uses two EYDF routes:
%   1) adaptive_frozen : fast effective-gain approximation that restores
%      the needed net round-trip gain for paper-style scans.
%   2) fixed_rategain  : conservative fallback to the original fixed-step
%      rate-equation path.
%
% We keep the route explicit because the cavity now includes an additional
% SMF feedback loss path; if the gain segment is numerically too conservative,
% the cavity simply decays to zero even though the rest of the loop is stable.

    logThisRt = should_log_rt(state.rt, project);
    if logThisRt
        fprintf('[EYDF] rt=%d: enter el_propagate_eydf\n', state.rt);
        drawnow;
    end

    if isfield(model, 'sim_gain0') && ~isempty(model.sim_gain0)
        if logThisRt
            fprintf('[EYDF] rt=%d: build_segment_sim from model.sim_gain0\n', state.rt);
            drawnow;
        end
        simA = build_segment_sim(model.sim_gain0, model.cfgConv.simA, model.fiber_gain.L0);
    else
        if logThisRt
            fprintf('[EYDF] rt=%d: build_segment_sim from model.sim0\n', state.rt);
            drawnow;
        end
        simA = build_segment_sim(model.sim0, model.cfgConv.simA, model.fiber_gain.L0);
    end

    fastMode = isfield(project, 'runtime') && isfield(project.runtime, 'fast_mode') && ...
        logical(project.runtime.fast_mode);
    coarseMode = fastMode || state.Nt <= 2048;
    gainRoute = local_get_eydf_gain_route(project);
    aseEnabledProject = isfield(project, 'gain') && isstruct(project.gain) && ...
        isfield(project.gain, 'include_ASE') && logical(project.gain.include_ASE);

    simA.gain_model = 2;
    simA.gpu_yes = isfield(project,'runtime') && ...
        isfield(project.runtime,'gain_gpu') && logical(project.runtime.gain_gpu);
    if simA.gpu_yes
        % Installed fixed-rate-gain CUDA kernels have double prototypes.
        simA.precision = 'double';
    end
    simA.safe_mode = true;
    simA.force_no_adaptive = strcmp(gainRoute, 'fixed_rategain');
    if isfield(project,'runtime') && isstruct(project.runtime) && ...
            isfield(project.runtime,'sponRS_noise_route') && ...
            ~isempty(project.runtime.sponRS_noise_route)
        noiseRoute=char(string(project.runtime.sponRS_noise_route));
        if ~strcmp(noiseRoute,'fixed_segment_legacy_sponRS')
            error('el_propagate_eydf:InvalidSponRSNoiseRoute', ...
                'Unknown opt-in spontaneous Raman noise route: %s',noiseRoute);
        end
        simA.sponRS_noise_route=noiseRoute;
    end
    if isfield(project,'runtime') && ...
            isfield(project.runtime,'enforce_gain_grid_coverage') && ...
            logical(project.runtime.enforce_gain_grid_coverage)
        guardInterval_m = local_runtime_value(project.runtime, ...
            'gain_guard_interval_m',0.1);
        if ~isscalar(guardInterval_m) || ~isfinite(guardInterval_m) || ...
                guardInterval_m<=0
            error('el_propagate_eydf:InvalidGainGuardInterval', ...
                'gain_guard_interval_m must be a positive finite scalar.');
        end
        simA.gain_coverage_guard = struct('enabled',true, ...
            'interval_m',guardInterval_m,'max_detuning_THz', ...
            local_runtime_value(project.runtime,'gain_band_max_detuning_THz',15), ...
            'max_fraction', ...
            local_runtime_value(project.runtime,'gain_grid_max_fraction',1e-3));
        if isfield(project.runtime,'gain_guard_checkpoint_file') && ...
                ~isempty(project.runtime.gain_guard_checkpoint_file)
            checkpointFile = project.runtime.gain_guard_checkpoint_file;
            if isstring(checkpointFile) && isscalar(checkpointFile)
                checkpointFile = char(checkpointFile);
            end
            if ~ischar(checkpointFile) || ~isrow(checkpointFile) || ...
                    isempty(strtrim(checkpointFile))
                error('el_propagate_eydf:InvalidGainCheckpointPath', ...
                    'gain_guard_checkpoint_file must be a nonempty path.');
            end
            [checkpointDir,~,checkpointExt] = fileparts(checkpointFile);
            if ~strcmpi(checkpointExt,'.mat') || ...
                    isempty(checkpointDir) || ~isfolder(checkpointDir)
                error('el_propagate_eydf:InvalidGainCheckpointPath', ...
                    'Gain checkpoint must be a .mat file in an existing output directory.');
            end
            if isfile(checkpointFile)
                error('el_propagate_eydf:GainCheckpointExists', ...
                    'Refusing to overwrite the existing gain checkpoint: %s', ...
                    checkpointFile);
            end
            simA.gain_coverage_guard.checkpoint_file = checkpointFile;
        end
    end

    if coarseMode
        if strcmp(gainRoute, 'adaptive_frozen')
            simA.deltaZ = min(max(simA.deltaZ, 3e-3), 5e-3);
        else
            simA.deltaZ = min(max(simA.deltaZ, 5e-3), 7.5e-3);
        end
        simA.pulse_centering = false;
        simA.center_every = Inf;
        simA.window_every = Inf;
        simA.progress_bar = false;
    else
        simA.deltaZ = min(simA.deltaZ, 5e-3);
    end

    num_modes_local = size(state.field.fields, 2);
    if num_modes_local > 1
        simA.step_method = 'MPA';
        if ~isfield(simA, 'MPA') || ~isstruct(simA.MPA)
            simA.MPA = struct();
        end
        if ~isfield(simA.MPA, 'M') || isempty(simA.MPA.M)
            simA.MPA.M = 8;
        end
        if ~isfield(simA.MPA, 'n_tot_max') || isempty(simA.MPA.n_tot_max)
            simA.MPA.n_tot_max = 20;
        end
        if ~isfield(simA.MPA, 'n_tot_min') || isempty(simA.MPA.n_tot_min)
            simA.MPA.n_tot_min = 2;
        end
        if ~isfield(simA.MPA, 'tol') || isempty(simA.MPA.tol)
            simA.MPA.tol = 1e-6;
        end
        if coarseMode
            if strcmp(gainRoute, 'adaptive_frozen')
                simA.MPA.M = 4;
                simA.MPA.n_tot_max = 6;
                simA.MPA.tol = max(simA.MPA.tol, 1e-3);
            else
                simA.MPA.M = 6;
                simA.MPA.n_tot_max = min(max(simA.MPA.n_tot_max, 10), 12);
                simA.MPA.tol = max(simA.MPA.tol, 5e-4);
            end
        end
    else
        simA.step_method = 'RK4IP';
    end

    if aseEnabledProject
        if isfield(project.gain, 'ase_step_method') && ~isempty(project.gain.ase_step_method)
            aseStepMethod = upper(char(string(project.gain.ase_step_method)));
            if ismember(aseStepMethod, {'RK4IP', 'MPA'})
                simA.step_method = aseStepMethod;
            end
        end
        if isfield(project.gain, 'ase_deltaZ_m') && ~isempty(project.gain.ase_deltaZ_m)
            simA.deltaZ = double(project.gain.ase_deltaZ_m);
        end
        if isfield(simA, 'MPA') && isstruct(simA.MPA)
            if isfield(project.gain, 'ase_MPA_M') && ~isempty(project.gain.ase_MPA_M)
                simA.MPA.M = max(1, round(double(project.gain.ase_MPA_M)));
            end
            if isfield(project.gain, 'ase_MPA_n_tot_max') && ~isempty(project.gain.ase_MPA_n_tot_max)
                simA.MPA.n_tot_max = max(1, round(double(project.gain.ase_MPA_n_tot_max)));
            end
            if isfield(project.gain, 'ase_MPA_tol') && ~isempty(project.gain.ase_MPA_tol)
                simA.MPA.tol = double(project.gain.ase_MPA_tol);
            end
        end
    end

    if isfield(simA, 'adaptive_deltaZ') && isstruct(simA.adaptive_deltaZ)
        if coarseMode
            simA.adaptive_deltaZ.min_deltaZ = 2e-4;
        else
            simA.adaptive_deltaZ.min_deltaZ = 1e-4;
        end
        simA.adaptive_deltaZ.max_deltaZ = 5e-2;
    end

    simA.propagator_verbose = logThisRt && strcmp(gainRoute, 'adaptive_frozen');

    if simA.gpu_yes
        simA.gpuDevice = struct('Index',1);
    elseif isfield(simA, 'gpuDevice')
        simA = rmfield(simA, 'gpuDevice');
    end

    segHistCfg = get_segment_history_cfg(project, 'EYDF', model.fiber_gain.L0);
    if segHistCfg.enabled
        simA.capture_history = true;
        simA.save_period = segHistCfg.save_period_m;
    end

    if logThisRt
        fprintf('[EYDF] rt=%d: route=%s | gpu=%d | step=%s | deltaZ=%.3e | M=%d\n', ...
            state.rt, gainRoute, logical(simA.gpu_yes), simA.step_method, simA.deltaZ, num_modes_local);
        drawnow;
    end

    if logThisRt
        fprintf('[EYDF] rt=%d: before make_time_window\n', state.rt);
        drawnow;
    end
    simA.damped_freq_window = make_time_window( ...
        state.Nt, state.dt_ps, state.Nt * state.dt_ps, state.field.fields);
    if logThisRt
        fprintf('[EYDF] rt=%d: after make_time_window\n', state.rt);
        drawnow;
    end

    gainStruct = local_prepare_gain_struct(model.gain_rate_eqn, state, project, gainRoute);
    rollingRequested = false;
    if isfield(project,'runtime') && isstruct(project.runtime) && ...
            isfield(project.runtime,'rolling_gain_history') && ...
            ~isempty(project.runtime.rolling_gain_history)
        if ~isscalar(project.runtime.rolling_gain_history)
            error('el_propagate_eydf:InvalidRollingStorageFlag', ...
                'runtime.rolling_gain_history must be scalar.');
        end
        rollingRequested = logical(project.runtime.rolling_gain_history);
    end
    if rollingRequested
        if ~strcmp(gainRoute,'fixed_rategain') || ...
                gainStruct.copump_power<=0 || ...
                gainStruct.counterpump_power~=0 || ...
                gainStruct.include_ASE || ~gainStruct.ignore_ASE || ...
                gainStruct.reuse_data || gainStruct.linear_oscillator || ...
                ~isempty(gainStruct.saved_data)
            error('el_propagate_eydf:InvalidRollingStorageRegime', ...
                ['runtime.rolling_gain_history requires fixed_rategain, ' ...
                 'positive co-pump only, no native ASE, and ' ...
                 'runtime.enable_gain_cache=false.']);
        end
        simA.gain_forward_rolling = true;
    end
    if coarseMode
        gainStruct.verbose = false;
        if isfield(gainStruct, 'tol') && ~isempty(gainStruct.tol)
            gainStruct.tol = max(gainStruct.tol, 3e-3);
        end
        if isfield(gainStruct, 'max_iterations') && ~isempty(gainStruct.max_iterations)
            gainStruct.max_iterations = min(gainStruct.max_iterations, 8);
        end
    end
    if isfield(project, 'gain') && isstruct(project.gain)
        if isfield(project.gain, 'rate_tol') && ~isempty(project.gain.rate_tol)
            gainStruct.tol = double(project.gain.rate_tol);
        end
        if isfield(project.gain, 'rate_max_iterations') && ~isempty(project.gain.rate_max_iterations)
            gainStruct.max_iterations = max(1, round(double(project.gain.rate_max_iterations)));
        end
    end

    Ein = total_energy_pJ(state.field.fields, state.dt_ps);
    if logThisRt
        fprintf('[EYDF] rt=%d: before propagate_segment | Ein=%.3e pJ | gpu=%d\n', ...
            state.rt, Ein, logical(simA.gpu_yes));
        drawnow;
    end

    field_in = state.field;
    [state.field, propMeta, segTime, Eout, routeUsed] = propagate_eydf_with_retry_local( ...
        field_in, model.fiber_gain, simA, gainStruct, state.dt_ps, state.rt, coarseMode, logThisRt, gainRoute);

    if isfield(propMeta, 'saved_data')
        state.gain_saved_data = propMeta.saved_data;
    end
    if isfield(propMeta, 'Power')
        state.last_gain_power = propMeta.Power;
    else
        state.last_gain_power = [];
    end
    if isfield(propMeta, 'N2')
        state.last_gain_N2 = propMeta.N2;
    else
        state.last_gain_N2 = [];
    end

    if logThisRt
        fprintf('[EYDF] rt=%d: after propagate_segment | Eout=%.3e pJ | dt=%.2fs\n', ...
            state.rt, Eout, segTime);
        if ~strcmp(routeUsed, gainRoute)
            fprintf('[EYDF] rt=%d: route fallback -> %s\n', state.rt, routeUsed);
        end
        drawnow;
    end

    if logThisRt
        fprintf('[EYDF] rt=%d: Ein=%.3e pJ, Eout=%.3e pJ, ratio=%.3e\n', ...
            state.rt, Ein, Eout, safe_ratio(Eout, Ein));
        drawnow;
    end

    if segHistCfg.enabled
        state = store_segment_history(state, 'EYDF', propMeta, 0.0);
    end
end

function v=local_runtime_value(runtime,name,defaultValue)
v=defaultValue;
if isfield(runtime,name) && ~isempty(runtime.(name))
    v=double(runtime.(name));
end
assert(isscalar(v) && isfinite(v) && v>0, ...
    'Invalid XPH gain coverage parameter.');
end

function [field_out, propMeta, segTime, Eout, routeUsed] = propagate_eydf_with_retry_local(field_in, fiber_gain, simA, gainStruct, dt_ps, rt, fastMode, logThisRt, gainRoute)
    propMeta = struct();
    segTime = NaN;
    Eout = NaN;
    routeUsed = gainRoute;

    simList = {};
    gainList = {};
    routeList = {};

    simList{end+1} = simA; %#ok<AGROW>
    gainList{end+1} = gainStruct; %#ok<AGROW>
    routeList{end+1} = gainRoute; %#ok<AGROW>

    if fastMode
        simTry = simA;
        gainTry = gainStruct;
        simTry.deltaZ = min(simTry.deltaZ, 5e-3);
        if isfield(simTry, 'MPA') && isstruct(simTry.MPA)
            simTry.MPA.M = max(8, double(simTry.MPA.M));
        end
        if isfield(gainTry, 'tol') && ~isempty(gainTry.tol)
            gainTry.tol = max(gainTry.tol, 3e-3);
        end
        if isfield(gainTry, 'max_iterations') && ~isempty(gainTry.max_iterations)
            gainTry.max_iterations = min(max(gainTry.max_iterations, 8), 8);
        end
        simList{end+1} = simTry; %#ok<AGROW>
        gainList{end+1} = gainTry; %#ok<AGROW>
        routeList{end+1} = gainRoute; %#ok<AGROW>

        simTry = simA;
        gainTry = gainStruct;
        simTry.deltaZ = min(simTry.deltaZ, 3e-3);
        if isfield(simTry, 'MPA') && isstruct(simTry.MPA)
            simTry.MPA.M = max(10, double(simTry.MPA.M));
        end
        if isfield(gainTry, 'tol') && ~isempty(gainTry.tol)
            gainTry.tol = max(gainTry.tol, 1e-3);
        end
        if isfield(gainTry, 'max_iterations') && ~isempty(gainTry.max_iterations)
            gainTry.max_iterations = min(max(gainTry.max_iterations, 10), 10);
        end
        simList{end+1} = simTry; %#ok<AGROW>
        gainList{end+1} = gainTry; %#ok<AGROW>
        routeList{end+1} = gainRoute; %#ok<AGROW>
    end

    if strcmp(gainRoute, 'adaptive_frozen')
        simFallback = simA;
        gainFallback = gainStruct;
        simFallback.force_no_adaptive = true;
        gainFallback.reuse_data = false;
        gainFallback.saved_data = [];
        simList{end+1} = simFallback; %#ok<AGROW>
        gainList{end+1} = gainFallback; %#ok<AGROW>
        routeList{end+1} = 'fixed_rategain_fallback'; %#ok<AGROW>
    end

    fail_msgs = cell(0,1);
    field_out = field_in;
    success = false;

    for k = 1:numel(simList)
        simTry = simList{k};
        gainTry = gainList{k};
        routeTry = routeList{k};
        try
            requestedStep = simTry.deltaZ;
            simTry = fit_fixed_endpoint_mesh_local(simTry, fiber_gain.L0);
            if logThisRt && simTry.deltaZ ~= requestedStep
                fprintf('[EYDF] rt=%d: fixed endpoint mesh %.6g m -> %.6g m\n', ...
                    rt, requestedStep, simTry.deltaZ);
            end
            tSeg = tic;
            [field_try, propMetaTry] = propagate_segment(field_in, fiber_gain, simTry, gainTry);
            segTimeTry = toc(tSeg);
            EoutTry = total_energy_pJ(field_try.fields, dt_ps);

            if local_is_valid_field_eydf(field_try.fields) && isfinite(EoutTry)
                field_out = field_try;
                propMeta = propMetaTry;
                segTime = segTimeTry;
                Eout = EoutTry;
                routeUsed = routeTry;
                success = true;
                if k > 1
                    fprintf('[EYDF] rt=%d: recovered on retry %d | deltaZ=%.3e | route=%s\n', ...
                        rt, k, simTry.deltaZ, routeTry);
                    drawnow;
                end
                break;
            end

            fail_msgs{end+1,1} = sprintf('retry %d [%s]: invalid output at deltaZ=%.3e', ...
                k, routeTry, simTry.deltaZ); %#ok<AGROW>
        catch ME
            if isfield(simTry,'gain_coverage_guard') && ...
                    isstruct(simTry.gain_coverage_guard) && ...
                    isfield(simTry.gain_coverage_guard,'enabled') && ...
                    logical(simTry.gain_coverage_guard.enabled) && ...
                    strcmp(ME.identifier, ...
                    'SteppingCaller_rategain:InvalidCoverage')
                % A scientific grid warning is not a solver retry failure:
                % preserve its first z location and exact original message.
                rethrow(ME);
            end
            loc = '';
            if ~isempty(ME.stack)
                loc = sprintf(' at %s:%d', ME.stack(1).name, ME.stack(1).line);
            end
            fail_msgs{end+1,1} = sprintf('retry %d [%s]: deltaZ=%.3e failed%s: %s', ...
                k, routeTry, simTry.deltaZ, loc, ME.message); %#ok<AGROW>
            if fastMode && (logThisRt || k < numel(simList))
                fprintf('[EYDF] rt=%d: retry %d failed, switching to safer settings.\n', rt, k);
                drawnow;
            end
        end
    end

    if ~success
        error('el_propagate_eydf:PropagationFailed', ...
            'EYDF segment failed for all solver candidates:\n  %s', strjoin(fail_msgs, '\n  '));
    end
end

function sim = fit_fixed_endpoint_mesh_local(sim, length_m)
    endpointOnly = sim.save_period == 0 || sim.save_period == length_m;
    hasHistory = getf(sim, 'capture_history', false) || getf(sim, 'gain_forward_rolling', false);
    hasObserver = getf(getf(sim, 'gain_fixed_z_observer', struct()), 'enabled', false) || ...
        getf(getf(sim, 'gain_coverage_guard', struct()), 'enabled', false);
    if ~sim.force_no_adaptive || ~endpointOnly || hasHistory || hasObserver
        return;
    end

    ratio = length_m / sim.deltaZ;
    nearest = round(ratio);
    % Keep the original step when the propagator already accepts the ratio.
    if nearest >= 1 && abs(ratio - nearest) <= eps(ratio)
        return;
    end
    sim.deltaZ = length_m / max(1, ceil(ratio));
end

function tf = local_is_valid_field_eydf(U)
    tf = ~isempty(U) && isnumeric(U) && all(isfinite(U(:))) && any(abs(U(:)) > 0);
end

function gainRoute = local_get_eydf_gain_route(project)
    gainRoute = 'fixed_rategain';
    if isfield(project, 'runtime') && isstruct(project.runtime) && ...
            isfield(project.runtime, 'eydf_gain_route') && ~isempty(project.runtime.eydf_gain_route)
        gainRoute = lower(char(string(project.runtime.eydf_gain_route)));
    end
    if ~ismember(gainRoute, {'adaptive_frozen', 'fixed_rategain'})
        gainRoute = 'fixed_rategain';
    end
end

function gainStruct = local_prepare_gain_struct(gainStruct, state, project, gainRoute)
    if strcmp(gainRoute, 'adaptive_frozen')
        gainStruct.reuse_data = false;
        gainStruct.saved_data = [];
        gainStruct.linear_oscillator = false;
        gainStruct.include_ASE = false;
        gainStruct.ignore_ASE = true;
        return;
    end

    aseEnabled = isfield(gainStruct, 'include_ASE') && logical(gainStruct.include_ASE);
    if aseEnabled && isfield(project, 'gain') && isstruct(project.gain) && ...
            isfield(project.gain, 'ase_reuse_data') && ~isempty(project.gain.ase_reuse_data)
        gainStruct.reuse_data = logical(project.gain.ase_reuse_data);
    elseif isfield(project, 'runtime') && isfield(project.runtime, 'enable_gain_cache')
        gainStruct.reuse_data = logical(project.runtime.enable_gain_cache);
    else
        gainStruct.reuse_data = true;
    end
    if aseEnabled
        gainStruct.ignore_ASE = false;
    end

    if gainStruct.reuse_data
        if isfield(state, 'gain_saved_data') && ~isempty(state.gain_saved_data)
            gainStruct.saved_data = state.gain_saved_data;
        else
            gainStruct.saved_data = [];
        end
    else
        gainStruct.saved_data = [];
    end
end
