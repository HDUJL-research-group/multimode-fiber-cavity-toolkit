function [results, state] = run_solver(project, model, state, cavity)
%RUN_SOLVER Pipeline-based round-trip solver with stage heartbeat and diagnostics.
%
% 关键修复：
%   1) 使用 cavity 元数据驱动记录逻辑
%   2) 每圈写入输出端口日志、谱漂移、FixRes（时间+相位对齐）
%   3) 每圈保存输出端口复场快照
%   4) 补齐节点级日志
%   5) 正确导出输出端口最终场，而不是误把腔内场当输出场

    if nargin < 4 || isempty(cavity)
        cavity = build_cavity(project, model);
    end

    field_snapshots = {};
    field_snapshot_rt = [];

    if ~isfield(state, 'round') || isempty(state.round)
        state = init_round_buffer_local(state, project);
    end
    if ~isfield(state, 'output_snapshots') || isempty(state.output_snapshots)
        state.output_snapshots = cell(project.maxRT, 1);
    end
    if ~isfield(state, 'output_snapshot_rt') || isempty(state.output_snapshot_rt)
        state.output_snapshot_rt = nan(project.maxRT, 1);
    end

    total_tic = tic;
    rt_time_sec = nan(project.maxRT,1);
    recordNodeLogs = runtime_flag_local(project, 'record_node_logs', true);
    computeWalk = runtime_flag_local(project, 'compute_walk', true) && recordNodeLogs;

    if project.verbose
        fprintf('[RUN] maxRT=%d | log_stride=%d | snapshots=%d\n', ...
            project.maxRT, get_log_stride_local(project), get_snapshot_stride_local(project));
        drawnow;
    end

    disableConvStop = runtime_flag_local(project, 'disable_convergence_stop', false);

    for rt = 1:project.maxRT
        rt_tic = tic;
        state.rt = rt;
        state.U_port = [];
        state.round = reset_round_buffer_local(state.round);

        hb = project.verbose && should_stage_heartbeat_local(rt, project);

        if hb
            fprintf('[RT %3d/%3d] round start\n', rt, project.maxRT);
            drawnow;
        end

        % 记录腔起点 z = 0
        if recordNodeLogs
            state.round = record_current_node_local(state.round, project, state.field.fields, state.dt_ps, model);
        end

        for kk = 1:numel(cavity)
            elem = cavity{kk};

            stage_tic = tic;
            if hb
                fprintf('[RT %3d] -> %s\n', rt, elem.name);
                drawnow;
            end

            state = elem.fun(state, model, project);
            state.field = sync_field_cpu_mirror(state.field);
            ensure_valid_field_local(state.field, rt, elem.name);

            if strcmpi(elem.name, 'Output')
                state = update_output_logs_local(state, rt);
                state = save_output_snapshot_local(state, rt, project);
            end

            if recordNodeLogs && isfield(elem, 'record_after') && elem.record_after
                Urec = get_record_source_local(state, elem);
                state.round = record_current_node_local(state.round, project, Urec, state.dt_ps, model);
            end

            if hb
                fprintf('[RT %3d] <- %s (%.2fs)\n', rt, elem.name, toc(stage_tic));
                drawnow;
            end
        end

        stage_tic = tic;
        if hb
            fprintf('[RT %3d] -> Cleanup/Diagnostics\n', rt);
            drawnow;
        end

        state.field.fields = spatial_mode_filter(state.field.fields, 1:state.Mused);
        state.field = sync_field_cpu_mirror(state.field);
        ensure_valid_field_local(state.field, rt, 'Cleanup');

        state.logs.Elog(rt) = total_energy_pJ(state.field.fields, state.dt_ps);
        state.logs.CenterLog(rt,:) = pulse_center_ps(state.field.fields, state.dt_ps);

        if computeWalk
            [state.logs.WalkRMS(rt), refm] = compute_walkoff_rms( ...
                state.round.center_history, state.round.energy_history, ...
                state.Nt, state.dt_ps * 1e-12, model.cfgConv.ref_mode_policy);
        else
            state.logs.WalkRMS(rt) = NaN;
            refm = NaN;
        end

        if recordNodeLogs
            state = write_round_logs_local(state, rt);
        end

        if ~isempty(state.U_port)
            [fixAligned, fixInfo] = compute_fixed_point_residual(state.U_port, state.Uprev_OC);
            state.logs.FixRes(rt)       = fixAligned;
            state.logs.FixRes_raw(rt)   = fixInfo.raw;
            state.logs.FixRes_phase(rt) = fixInfo.phase;
            state.logs.FixShift(rt)     = fixInfo.best_shift;

            [state.logs.Dspec(rt), state.Sprev] = compute_spectral_drift_metric(state.U_port, state.Sprev);
            state.Uprev_OC = gather_if_needed(state.U_port);
        else
            state.logs.FixRes(rt)       = NaN;
            state.logs.FixRes_raw(rt)   = NaN;
            state.logs.FixRes_phase(rt) = NaN;
            state.logs.FixShift(rt)     = NaN;
            state.logs.Dspec(rt)        = NaN;
        end

        if computeWalk && should_log_rt(rt, project) && model.cfgConv.verbose && rt > 1
            fprintf('[walkRMS] rt=%d: %.2f fs (ref mode %d)\n', rt, state.logs.WalkRMS(rt), refm);
            drawnow;
        end

        ss = get_snapshot_stride_local(project);
        if ss > 0 && (mod(rt, ss) == 0 || rt == 1 || rt == project.maxRT)
            [field_snapshots, field_snapshot_rt] = save_field_snapshot_local( ...
                field_snapshots, field_snapshot_rt, state, rt);
        end

        if hb
            fprintf('[RT %3d] <- Cleanup/Diagnostics (%.2fs)\n', rt, toc(stage_tic));
            drawnow;
        end

        rt_time_sec(rt) = toc(rt_tic);

        if should_log_rt(rt, project)
            elapsed_sec = toc(total_tic);
            mean_rt_sec = mean(rt_time_sec(1:rt), 'omitnan');
            remain_rounds = project.maxRT - rt;
            eta_sec = max(0, remain_rounds * mean_rt_sec);

            E_cav  = safe_scalar_local(state.logs.Elog, rt);
            E_out  = safe_scalar_local(state.logs.EportLog, rt);
            FixRes = safe_scalar_local(state.logs.FixRes, rt);
            Dspec  = safe_scalar_local(state.logs.Dspec, rt);
            Wrms   = safe_scalar_local(state.logs.WalkRMS, rt);

            fprintf(['[RT %3d/%3d] dt=%7.2fs | avg=%7.2fs/rt | elapsed=%s | ETA=%s | ' ...
                     'Ecav=%10.3e pJ | Eout=%10.3e pJ | FixA=%10.3e | Dspec=%10.3e | Walk=%9.2f fs\n'], ...
                rt, project.maxRT, rt_time_sec(rt), mean_rt_sec, ...
                fmt_duration_local(elapsed_sec), fmt_duration_local(eta_sec), ...
                E_cav, E_out, FixRes, Dspec, Wrms);
            drawnow;
        end

        [stopEarly, earlyReason] = should_early_stop_local(state, project);
        if stopEarly
            if project.verbose
                fprintf('[STOP] rt=%d, %s\n', rt, earlyReason);
                drawnow;
            end
            break;
        end

        if ~disableConvStop
            [stopConv, flags] = convergence_check( ...
                rt, state.logs.EportLog, state.logs.FracLog, ...
                state.logs.FixRes, state.logs.Dspec, state.logs.WalkRMS, ...
                model.cfgConv);

            if stopConv
                if project.verbose
                    fprintf('Converged at rt=%d  [E=%d | Frac=%d | Fix=%d | Spec=%d | Walk=%d]\n', ...
                        rt, flags.E, flags.F, flags.Fix, flags.Spec, flags.Walk);
                    drawnow;
                end
                break;
            end
        end
    end

    rt_final = state.rt;
    total_elapsed_sec = toc(total_tic);

    if project.verbose
        fprintf('Done. Rounds=%d, Energy(after cleanup)=%.3g pJ, TotalTime=%s\n', ...
            rt_final, state.logs.Elog(rt_final), fmt_duration_local(total_elapsed_sec));
        drawnow;
    end

    results = package_results( ...
        state.U_port, state.field.fields, state.dt_ps, state.t_ps, model.sim0.f0, ...
        state.round.save_z, state.round.center_history, state.round.energy_history, ...
        state.logs.Elog, state.logs.CenterLog, state.logs.EportLog, state.logs.FracLog, ...
        state.logs.FixRes, state.logs.Dspec, state.logs.WalkRMS, ...
        state.logs.EnodeLog, state.logs.CenterNodeLog, state.logs.DelayNodeLog, rt_final, ...
        state.output_snapshots, state.output_snapshot_rt, ...
        state.logs.FixRes_raw, state.logs.FixRes_phase, state.logs.FixShift, ...
        state.round.field_history, state.segment_history);

    if ~isempty(field_snapshots)
        results.field_snapshots = field_snapshots;
        results.field_snapshot_rt = field_snapshot_rt;
    end
    if isfield(project, 'Znode_labels') && ~isempty(project.Znode_labels)
        results.znode_labels = project.Znode_labels;
    end

    if isfield(state.logs, 'SMFCaptureRatio')
        results.SMFCaptureRatio = state.logs.SMFCaptureRatio(1:rt_final);
    end
    if isfield(state.logs, 'SMFInjectRatio')
        results.SMFInjectRatio = state.logs.SMFInjectRatio(1:rt_final);
    end
    if isfield(state.logs, 'NPRPhiLog')
        results.NPRPhiLog = state.logs.NPRPhiLog(1:rt_final);
    end
    if isfield(state.logs, 'NPRLocalScoreLog')
        results.NPRLocalScoreLog = state.logs.NPRLocalScoreLog(1:rt_final);
    end
    if isfield(state.logs, 'NPRGlobalScoreLog')
        results.NPRGlobalScoreLog = state.logs.NPRGlobalScoreLog(1:rt_final);
    end
    if isfield(state.logs, 'NPRTransmissionLog')
        results.NPRTransmissionLog = state.logs.NPRTransmissionLog(1:rt_final);
    end
    if isfield(state.logs, 'NPRModeTransLog')
        results.NPRModeTransLog = state.logs.NPRModeTransLog(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRPhiNLMedLog')
        results.NPRPhiNLMedLog = state.logs.NPRPhiNLMedLog(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRPhiNLP90Log')
        results.NPRPhiNLP90Log = state.logs.NPRPhiNLP90Log(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRPhiSPMMeanLog')
        results.NPRPhiSPMMeanLog = state.logs.NPRPhiSPMMeanLog(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRPhiXPMMeanLog')
        results.NPRPhiXPMMeanLog = state.logs.NPRPhiXPMMeanLog(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRXPMRatioLog')
        results.NPRXPMRatioLog = state.logs.NPRXPMRatioLog(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRDelayBeforeLog_ps')
        results.NPRDelayBeforeLog_ps = state.logs.NPRDelayBeforeLog_ps(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRDelayAfterLog_ps')
        results.NPRDelayAfterLog_ps = state.logs.NPRDelayAfterLog_ps(1:rt_final, :);
    end
    if isfield(state.logs, 'NPRWalkRMSBefore_ps')
        results.NPRWalkRMSBefore_ps = state.logs.NPRWalkRMSBefore_ps(1:rt_final);
    end
    if isfield(state.logs, 'NPRWalkRMSAfter_ps')
        results.NPRWalkRMSAfter_ps = state.logs.NPRWalkRMSAfter_ps(1:rt_final);
    end
    if isfield(state.logs, 'NPRWalkSpreadBefore_ps')
        results.NPRWalkSpreadBefore_ps = state.logs.NPRWalkSpreadBefore_ps(1:rt_final);
    end
    if isfield(state.logs, 'NPRWalkSpreadAfter_ps')
        results.NPRWalkSpreadAfter_ps = state.logs.NPRWalkSpreadAfter_ps(1:rt_final);
    end
    if isfield(state.logs, 'FilterEinModeLog_pJ')
        results.FilterEinModeLog_pJ = state.logs.FilterEinModeLog_pJ(1:rt_final, :);
    end
    if isfield(state.logs, 'FilterEoutModeLog_pJ')
        results.FilterEoutModeLog_pJ = state.logs.FilterEoutModeLog_pJ(1:rt_final, :);
    end
    if isfield(state.logs, 'FilterRejectedModeLog_pJ')
        results.FilterRejectedModeLog_pJ = state.logs.FilterRejectedModeLog_pJ(1:rt_final, :);
    end
    if isfield(state.logs, 'FilterRejectedFracLog')
        results.FilterRejectedFracLog = state.logs.FilterRejectedFracLog(1:rt_final, :);
    end
    if isfield(state.logs, 'FilterModeLossRatioLog')
        results.FilterModeLossRatioLog = state.logs.FilterModeLossRatioLog(1:rt_final, :);
    end
    if isfield(state.logs, 'FilterRejectedGroupLog')
        results.FilterRejectedGroupLog = state.logs.FilterRejectedGroupLog(1:rt_final, :);
    end

    results.meta = struct();
    if isfield(project, 'Znode_labels') && ~isempty(project.Znode_labels)
        results.meta.znode_labels = project.Znode_labels;
    end
    if isfield(state, 'filter_center_locked_nm')
        results.meta.filter_center_locked_nm = state.filter_center_locked_nm;
    else
        results.meta.filter_center_locked_nm = NaN;
    end
    results.meta.num_modes_used = state.Mused;
    results.meta.project_paths = project.paths;
    results.meta.rt_time_sec = rt_time_sec(1:rt_final);
    results.meta.total_wallclock_sec = total_elapsed_sec;
    results.meta.node_count_recorded = state.round.z_write_idx;
    if isfield(model, 'smf') && isstruct(model.smf) && isfield(model.smf, 'enabled') && model.smf.enabled
        results.meta.smf_projection_cfg = model.smf.projection_cfg;
        if isfield(model.smf, 'reinject_mode_fraction')
            results.meta.smf_reinject_mode_fraction = model.smf.reinject_mode_fraction;
        end
    end
    if isfield(model, 'gain_rate_eqn') && isstruct(model.gain_rate_eqn)
        results.meta.pump_model = 'incoherent multimode/cladding pump overlap';
        if isfield(model.gain_rate_eqn, 'pump_wavelength_nm')
            results.meta.pump_wavelength_nm = model.gain_rate_eqn.pump_wavelength_nm;
        end
        if isfield(model.gain_rate_eqn, 'copump_power')
            results.meta.copump_power_W = model.gain_rate_eqn.copump_power;
        end
        if isfield(model.gain_rate_eqn, 'pump_model_note')
            results.meta.pump_model_note = model.gain_rate_eqn.pump_model_note;
        end
    end
    if isfield(state, 'npr_ctrl') && isstruct(state.npr_ctrl) && ~isempty(state.npr_ctrl)
        results.meta.npr_auto = state.npr_ctrl;
    end
    if isfield(project, 'npr') && isstruct(project.npr) && isfield(project.npr, 'model')
        results.meta.npr_model = char(string(project.npr.model));
    end
    if isfield(results, 'NPRPhiNLMedLog')
        results.meta.npr_diag_units = struct( ...
            'phi', 'rad', ...
            'transmission', 'ratio', ...
            'xpm_to_spm', 'ratio');
    end
end

function state = init_round_buffer_local(state, project)
    Nz = numel(project.Znodes_m);
    keepNodeFields = runtime_flag_local(project, 'record_node_fields', false);
    if keepNodeFields
        fieldHistory = cell(Nz,1);
    else
        fieldHistory = {};
    end
    state.round = struct( ...
        'save_z', nan(Nz,1), ...
        'center_history', nan(Nz, state.Mused), ...
        'energy_history', nan(Nz, state.Mused), ...
        'field_history', {fieldHistory}, ...
        'z_write_idx', 0);
end

function roundBuf = reset_round_buffer_local(roundBuf)
    roundBuf.save_z(:) = NaN;
    roundBuf.center_history(:) = NaN;
    roundBuf.energy_history(:) = NaN;
    if isfield(roundBuf, 'field_history')
        if iscell(roundBuf.field_history)
            roundBuf.field_history(:) = {[]};
        else
            roundBuf.field_history = {};
        end
    end
    roundBuf.z_write_idx = 0;
end

function roundBuf = record_current_node_local(roundBuf, project, U, dt_ps, model)
    if isempty(U)
        return;
    end

    centerTh_pJ = 1e-6;
    if nargin >= 5 && isstruct(model) && isfield(model, 'center_E_th_pJ') && ~isempty(model.center_E_th_pJ)
        centerTh_pJ = model.center_E_th_pJ;
    end

    [roundBuf.save_z, roundBuf.center_history, roundBuf.energy_history, roundBuf.z_write_idx] = ...
        record_node_inline(roundBuf.save_z, roundBuf.center_history, roundBuf.energy_history, ...
            roundBuf.z_write_idx, project.Znodes_m, U, dt_ps, ...
            'CenterEnergyThresholdpJ', centerTh_pJ);

    if runtime_flag_local(project, 'record_node_fields', false) && ...
            isfield(roundBuf, 'field_history') && iscell(roundBuf.field_history) && ...
            roundBuf.z_write_idx <= numel(roundBuf.field_history)
        roundBuf.field_history{roundBuf.z_write_idx} = double(gather_if_needed(U));
    end
end

function Urec = get_record_source_local(state, elem)
    Urec = [];
    sourceName = 'field';
    if isfield(elem, 'record_source') && ~isempty(elem.record_source)
        sourceName = char(elem.record_source);
    end

    switch lower(strtrim(sourceName))
        case 'port'
            if isfield(state, 'U_port') && ~isempty(state.U_port)
                Urec = state.U_port;
            elseif isfield(state, 'field') && isfield(state.field, 'fields')
                Urec = state.field.fields;
            end
        otherwise
            if isfield(state, 'field') && isfield(state.field, 'fields')
                Urec = state.field.fields;
            elseif isfield(state, 'U_port')
                Urec = state.U_port;
            end
    end
end

function state = update_output_logs_local(state, rt)
    if ~isfield(state, 'U_port') || isempty(state.U_port)
        state.logs.EportLog(rt) = NaN;
        state.logs.FracLog(rt,:) = NaN;
        return;
    end

    Eport = total_energy_pJ(state.U_port, state.dt_ps);
    Em = per_mode_energy_pJ(state.U_port, state.dt_ps);
    frac = nan(1, state.Mused);

    if ~isempty(Em)
        Em = double(Em(:)).';
        nCopy = min(numel(Em), state.Mused);
        frac(1:nCopy) = Em(1:nCopy);

        Esum = sum(Em(1:nCopy), 'omitnan');
        if isfinite(Esum) && Esum > 0
            frac(1:nCopy) = Em(1:nCopy) ./ Esum;
        else
            frac(1:nCopy) = NaN;
        end
    end

    state.logs.EportLog(rt) = Eport;
    state.logs.FracLog(rt,:) = frac;
end

function state = save_output_snapshot_local(state, rt, project)
    ss = get_output_snapshot_stride_local(project);
    if ss == 0
        return;
    end
    if ~(rt == 1 || rt == project.maxRT || mod(rt-1, ss) == 0)
        return;
    end

    if numel(state.output_snapshots) < rt
        state.output_snapshots{rt,1} = [];
    end
    if numel(state.output_snapshot_rt) < rt
        state.output_snapshot_rt(rt,1) = NaN;
    end

    if isfield(state, 'U_port') && ~isempty(state.U_port)
        state.output_snapshots{rt,1} = double(gather_if_needed(state.U_port));
    else
        state.output_snapshots{rt,1} = [];
    end
    state.output_snapshot_rt(rt,1) = rt;
end

function state = write_round_logs_local(state, rt)
    nrec = state.round.z_write_idx;
    for idx = 1:nrec
        [state.logs.EnodeLog, state.logs.CenterNodeLog, state.logs.DelayNodeLog] = ...
            write_round_node_logs(rt, idx, ...
                state.logs.EnodeLog, state.logs.CenterNodeLog, state.logs.DelayNodeLog, ...
                state.round.center_history, state.round.energy_history);
    end
end

function [snapshots, rt_list] = save_field_snapshot_local(snapshots, rt_list, state, rt)
    if isfield(state, 'U_port') && ~isempty(state.U_port)
        U = state.U_port;
    else
        U = state.field.fields;
    end

    if isa(U, 'gpuArray')
        U = gather(U);
    end

    snapshots{end+1} = U; %#ok<AGROW>
    rt_list(end+1,1) = rt; %#ok<AGROW>
end

function tf = should_stage_heartbeat_local(rt, project)
    tf = (rt == 1);
    if isfield(project, 'runtime') && isfield(project.runtime, 'stage_heartbeat')
        tf = logical(project.runtime.stage_heartbeat) || (rt == 1);
    end
end

function stride = get_log_stride_local(project)
    stride = 5;
    if isfield(project, 'runtime') && isfield(project.runtime, 'log_stride')
        stride = project.runtime.log_stride;
    end
end

function ss = get_snapshot_stride_local(project)
    ss = 0;
    if isfield(project, 'runtime') && isfield(project.runtime, 'field_snapshot_stride')
        ss = project.runtime.field_snapshot_stride;
    end
end

function ss = get_output_snapshot_stride_local(project)
    ss = 1;
    if isfield(project, 'runtime') && isfield(project.runtime, 'output_snapshot_stride')
        ss = project.runtime.output_snapshot_stride;
    end
end

function x = safe_scalar_local(v, idx)
    x = NaN;
    if isempty(v) || numel(v) < idx
        return;
    end
    x = v(idx);
    if isempty(x) || ~isfinite(x)
        x = NaN;
    end
end

function s = fmt_duration_local(sec)
    sec = max(0, round(double(sec)));
    hh = floor(sec / 3600);
    mm = floor(mod(sec, 3600) / 60);
    ss = mod(sec, 60);
    s = sprintf('%02d:%02d:%02d', hh, mm, ss);
end

function [tf, reason] = should_early_stop_local(state, project)
    tf = false;
    reason = '';

    if ~isfield(project, 'runtime') || ~isfield(project.runtime, 'enable_early_stop')
        return;
    end
    if ~project.runtime.enable_early_stop
        return;
    end
    if ~isfield(project.runtime, 'early_stop_after_rt')
        return;
    end
    if state.rt < project.runtime.early_stop_after_rt
        return;
    end

    if isfield(project.runtime, 'min_cavity_energy_pJ')
        Ecav = state.logs.Elog(state.rt);
        if isfinite(Ecav) && Ecav < project.runtime.min_cavity_energy_pJ
            tf = true;
            reason = sprintf('cavity energy too low: %.3e pJ', Ecav);
            return;
        end
    end

    if isfield(project.runtime, 'max_walk_rms_fs')
        Wrms = state.logs.WalkRMS(state.rt);
        if isfinite(Wrms) && Wrms > project.runtime.max_walk_rms_fs
            tf = true;
            reason = sprintf('WalkRMS too large: %.3e fs', Wrms);
            return;
        end
    end
end

function tf = runtime_flag_local(project, fieldName, defaultValue)
    tf = defaultValue;
    if isfield(project, 'runtime') && isfield(project.runtime, fieldName) && ~isempty(project.runtime.(fieldName))
        tf = logical(project.runtime.(fieldName));
    end
end

function ensure_valid_field_local(field, rt, stageName)
    if ~isfield(field, 'fields') || isempty(field.fields) || ~isnumeric(field.fields)
        error('run_solver:InvalidFieldAfterStage', ...
            'Round-trip %d produced an empty/non-numeric field after stage "%s".', rt, stageName);
    end
    if any(~isfinite(field.fields(:)))
        error('run_solver:NonFiniteFieldAfterStage', ...
            'Round-trip %d produced a non-finite field after stage "%s".', rt, stageName);
    end
end
