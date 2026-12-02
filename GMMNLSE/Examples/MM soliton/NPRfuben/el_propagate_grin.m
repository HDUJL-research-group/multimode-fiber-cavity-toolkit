function state = el_propagate_grin(state, model, project)
%EL_PROPAGATE_GRIN Passive GRIN propagation for the paper-style cavity.
%
% Logic:
%   1) use the GRIN-specific default sim (`model.sim_grin0`)
%   2) stay on passive multimode adaptive MPA
%   3) do not apply the damped time window in this passive segment
%   4) retry with a smaller large step if the output becomes nonphysical

    logThisRt = should_log_rt(state.rt, project);
    fastMode = isfield(project, 'runtime') && isfield(project.runtime, 'fast_mode') && ...
        logical(project.runtime.fast_mode);
    coarseMode = fastMode || state.Nt <= 2048;

    if logThisRt
        fprintf('[GRIN] rt=%d: enter el_propagate_grin\n', state.rt);
        drawnow;
    end

    assert(isfield(model, 'sim_grin0') && ~isempty(model.sim_grin0), ...
        'el_propagate_grin:MissingSimGrin0', 'model.sim_grin0 is missing.');

    simB = build_segment_sim(model.sim_grin0, model.cfgConv.simB, model.fiber_grin.L0);
    simB.gain_model = 0;
    simB.force_no_adaptive = false;
    simB.step_method = 'MPA';
    simB.gpu_yes = false;
    simB.safe_mode = true;
    simB.progress_bar = false;
    simB.propagator_verbose = logThisRt;
    simB.damped_freq_window = [];
    simB.heartbeat_every = 10000;

    if isfield(simB, 'gpuDevice')
        simB = rmfield(simB, 'gpuDevice');
    end

    segHistCfg = get_segment_history_cfg(project, 'GRIN', model.fiber_grin.L0);
    if segHistCfg.enabled
        simB.capture_history = true;
        simB.save_period = segHistCfg.save_period_m;
    end

    if ~isfield(simB, 'MPA') || ~isstruct(simB.MPA)
        simB.MPA = struct();
    end
    if ~isfield(simB.MPA, 'M') || isempty(simB.MPA.M)
        simB.MPA.M = 6;
    end
    if ~isfield(simB.MPA, 'n_tot_max') || isempty(simB.MPA.n_tot_max)
        simB.MPA.n_tot_max = 16;
    end
    if ~isfield(simB.MPA, 'n_tot_min') || isempty(simB.MPA.n_tot_min)
        simB.MPA.n_tot_min = 2;
    end
    if ~isfield(simB.MPA, 'tol') || isempty(simB.MPA.tol)
        simB.MPA.tol = 1e-4;
    end

    if coarseMode
        deltaZ_try = [1e-3 5e-4];
        simB.MPA.M = 4;
        simB.MPA.n_tot_max = 6;
        simB.MPA.tol = max(simB.MPA.tol, 1e-3);
        simB.adaptive_deltaZ.threshold = max(simB.adaptive_deltaZ.threshold, 2e-3);
    else
        deltaZ_try = [1e-3 5e-4 2e-4];
        simB.MPA.M = max(6, simB.MPA.M);
        simB.MPA.n_tot_max = min(max(simB.MPA.n_tot_max, 10), 14);
        simB.MPA.tol = max(simB.MPA.tol, 1e-4);
        simB.adaptive_deltaZ.threshold = max(simB.adaptive_deltaZ.threshold, 1e-3);
    end
    if ~isfield(simB.adaptive_deltaZ, 'min_deltaZ') || isempty(simB.adaptive_deltaZ.min_deltaZ)
        simB.adaptive_deltaZ.min_deltaZ = 1e-4;
    end
    if ~isfield(simB.adaptive_deltaZ, 'max_deltaZ') || isempty(simB.adaptive_deltaZ.max_deltaZ)
        simB.adaptive_deltaZ.max_deltaZ = 5e-3;
    end
    simB.adaptive_deltaZ.max_deltaZ = min(simB.adaptive_deltaZ.max_deltaZ, 5e-3);
    simB.adaptive_deltaZ.min_deltaZ = min(simB.adaptive_deltaZ.min_deltaZ, 1e-4);

    if ~coarseMode && isfield(model, 'cfgConv') && isstruct(model.cfgConv) && ...
            isfield(model.cfgConv, 'simB') && isstruct(model.cfgConv.simB) && ...
            isfield(model.cfgConv.simB, 'deltaZ') && ~isempty(model.cfgConv.simB.deltaZ)
        deltaZ_try = unique([double(model.cfgConv.simB.deltaZ) deltaZ_try], 'stable');
    end
    deltaZ_try = deltaZ_try(isfinite(deltaZ_try) & deltaZ_try > 0);

    state.field = sync_field_cpu_mirror(state.field);
    Ein = total_energy_pJ(state.field.fields, state.dt_ps);
    field_in = state.field;

    if logThisRt
        fprintf('[GRIN] rt=%d: mode=PASSIVE-MPA-ADAPTIVE | gpu=%d | deltaZ=%.3e | M=%d\n', ...
            state.rt, logical(simB.gpu_yes), deltaZ_try(1), size(state.field.fields,2));
        drawnow;
    end

    success = false;
    segTime = NaN;
    Eout = NaN;
    fail_msgs = cell(0,1);

    for kz = 1:numel(deltaZ_try)
        simTry = simB;
        simTry.deltaZ = deltaZ_try(kz);

        if logThisRt
            fprintf('[GRIN] rt=%d: try adaptive MPA | Ein=%.3e pJ | deltaZ=%.3e | min=%.3e | max=%.3e | M=%d\n', ...
                state.rt, Ein, simTry.deltaZ, simTry.adaptive_deltaZ.min_deltaZ, ...
                simTry.adaptive_deltaZ.max_deltaZ, simTry.MPA.M);
            drawnow;
        end

        try
            tSeg = tic;
            [field_try, propMetaTry] = propagate_segment(field_in, model.fiber_grin, simTry, []);
            segTimeTry = toc(tSeg);
            EoutTry = total_energy_pJ(field_try.fields, state.dt_ps);
            ratioTry = safe_ratio(EoutTry, Ein);

            if local_is_valid_field(field_try.fields) && isfinite(EoutTry) && EoutTry > 0 && ...
                    local_passive_energy_ratio_ok(ratioTry)
                state.field = field_try;
                segTime = segTimeTry;
                Eout = EoutTry;
                success = true;
                if segHistCfg.enabled
                    state = store_segment_history(state, 'GRIN', propMetaTry, project.fiber.eydf_L0_m);
                end

                if logThisRt
                    fprintf('[GRIN] rt=%d: adaptive MPA success | Eout=%.3e pJ | dt=%.2fs | ratio=%.3e | deltaZ=%.3e\n', ...
                        state.rt, Eout, segTime, ratioTry, simTry.deltaZ);
                    drawnow;
                end
                break;
            end

            fail_msgs{end+1,1} = sprintf('adaptive MPA deltaZ=%.3e invalid: %s', ...
                simTry.deltaZ, local_invalid_reason(field_try.fields, EoutTry, ratioTry)); %#ok<AGROW>
        catch ME
            fail_msgs{end+1,1} = sprintf('adaptive MPA deltaZ=%.3e failed: %s', ...
                simTry.deltaZ, ME.message); %#ok<AGROW>
        end
    end

    if ~success
        error('el_propagate_grin:PropagationFailed', ...
            'GRIN segment failed for all solver candidates:\n  %s', strjoin(fail_msgs, '\n  '));
    end

    if logThisRt
        fprintf('[GRIN] rt=%d: Ein=%.3e pJ, Eout=%.3e pJ, ratio=%.3e\n', ...
            state.rt, Ein, Eout, safe_ratio(Eout, Ein));
        drawnow;
    end
end

function tf = local_is_valid_field(U)
    tf = ~isempty(U) && isnumeric(U) && all(isfinite(U(:))) && any(abs(U(:)) > 0);
end

function tf = local_passive_energy_ratio_ok(r)
    tf = isfinite(r) && r > 0 && r >= 0.5 && r <= 1.5;
end

function msg = local_invalid_reason(U, EoutTry, ratioTry)
    if isempty(U) || ~isnumeric(U)
        msg = 'empty/non-numeric field';
        return;
    end
    if any(isnan(U(:)))
        msg = 'NaN field';
        return;
    end
    if any(isinf(U(:)))
        msg = 'Inf field';
        return;
    end
    if ~any(abs(U(:)) > 0)
        msg = 'all-zero field';
        return;
    end
    if ~(isfinite(EoutTry) && EoutTry > 0)
        msg = sprintf('non-positive energy %.3e pJ', EoutTry);
        return;
    end
    msg = sprintf('passive energy ratio %.3e', ratioTry);
end
