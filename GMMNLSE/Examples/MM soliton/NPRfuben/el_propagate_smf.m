function state = el_propagate_smf(state, model, project)
%EL_PROPAGATE_SMF Propagate the projected field through the SMF segment.

    logThisRt = should_log_rt(state.rt, project);
    if logThisRt
        fprintf('[SMF] rt=%d: enter el_propagate_smf\n', state.rt);
        drawnow;
    end

    assert(isfield(model, 'smf') && isstruct(model.smf) && model.smf.enabled, ...
        'el_propagate_smf:MissingSMF', 'SMF model is not enabled.');

    simS = build_segment_sim(model.smf.sim0, model.cfgConv.simS, model.smf.fiber.L0);
    simS.gain_model = 0;
    simS.force_no_adaptive = false;
    simS.allow_adaptive_rk4ip = true;
    simS.step_method = 'RK4IP';
    simS.gpu_yes = false;
    simS.safe_mode = true;
    simS.precision = 'double';
    simS.progress_bar = false;
    simS.propagator_verbose = false;
    simS.damped_freq_window = [];

    if isfield(simS, 'gpuDevice')
        simS = rmfield(simS, 'gpuDevice');
    end

    if isfield(simS, 'adaptive_deltaZ') && isstruct(simS.adaptive_deltaZ)
        simS.adaptive_deltaZ.min_deltaZ = 1e-4;
        simS.adaptive_deltaZ.max_deltaZ = 5e-2;
    end

    segHistCfg = get_segment_history_cfg(project, 'SMF', model.smf.fiber.L0);
    if segHistCfg.enabled
        simS.capture_history = true;
        simS.save_period = segHistCfg.save_period_m;
    end

    state.field = sync_field_cpu_mirror(state.field);
    Ein = total_energy_pJ(state.field.fields, state.dt_ps);
    field_in = state.field;

    deltaZ_try = [5e-3 2e-3 1e-3 5e-4];
    success = false;
    fail_msgs = cell(0,1);
    Eout = NaN;

    for k = 1:numel(deltaZ_try)
        simTry = simS;
        simTry.deltaZ = deltaZ_try(k);
        try
            [field_try, propMetaTry] = propagate_segment(field_in, model.smf.fiber, simTry, []);
            EoutTry = total_energy_pJ(field_try.fields, state.dt_ps);
            ratioTry = safe_ratio(EoutTry, Ein);

            if local_is_valid_smf(field_try.fields) && isfinite(EoutTry) && EoutTry > 0 && ...
                    isfinite(ratioTry) && ratioTry > 0.25 && ratioTry < 4
                state.field = field_try;
                Eout = EoutTry;
                success = true;
                if segHistCfg.enabled
                    z0 = project.fiber.eydf_L0_m + project.fiber.grin_L0_m;
                    state = store_segment_history(state, 'SMF', propMetaTry, z0);
                end
                if logThisRt
                    fprintf('[SMF] rt=%d: adaptive RK4IP success | deltaZ=%.3e | ratio=%.3e\n', ...
                        state.rt, simTry.deltaZ, ratioTry);
                    drawnow;
                end
                break;
            end

            fail_msgs{end+1,1} = sprintf('deltaZ=%.3e invalid: %s', ...
                simTry.deltaZ, local_invalid_reason_smf(field_try.fields, EoutTry, ratioTry)); %#ok<AGROW>
        catch ME
            fail_msgs{end+1,1} = sprintf('deltaZ=%.3e failed: %s', simTry.deltaZ, ME.message); %#ok<AGROW>
        end
    end

    if ~success
        error('el_propagate_smf:PropagationFailed', ...
            'SMF segment failed for all solver candidates:\n  %s', strjoin(fail_msgs, '\n  '));
    end

    if logThisRt
        fprintf('[SMF] rt=%d: Ein=%.3e pJ, Eout=%.3e pJ, ratio=%.3e\n', ...
            state.rt, Ein, Eout, safe_ratio(Eout, Ein));
        drawnow;
    end
end

function tf = local_is_valid_smf(U)
    tf = ~isempty(U) && isnumeric(U) && all(isfinite(U(:))) && any(abs(U(:)) > 0);
end

function msg = local_invalid_reason_smf(U, EoutTry, ratioTry)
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
    msg = sprintf('energy ratio %.3e', ratioTry);
end
