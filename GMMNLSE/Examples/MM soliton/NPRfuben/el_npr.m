function state = el_npr(state, ~, project)
%EL_NPR Apply NPR stage, optionally with a slow-time self-tuning controller.

    opts = project.npr;
    ctrlCfg = get_control_cfg_local(opts);

    if ~ctrlCfg.enabled
        Ein = total_energy_pJ(state.field.fields, state.dt_ps);
        walkBefore = compute_npr_walk_local(state);
        [state.field.fields, nprDiag] = npr_stage_adaptive(state.field.fields, opts);
        walkAfter = compute_npr_walk_local(state);
        Eout = total_energy_pJ(state.field.fields, state.dt_ps);
        transRatio = Eout / max(Ein, eps);
        state = write_npr_logs_local(state, opts.phi_at_ref, NaN, transRatio, false, nprDiag, walkBefore, walkAfter);
        return;
    end

    if ~isfield(state, 'npr_ctrl') || isempty(state.npr_ctrl)
        state.npr_ctrl = init_controller_local(opts, ctrlCfg);
    end

    [state, state.npr_ctrl, improvedPrev] = ingest_previous_round_local(state, state.npr_ctrl);
    [phiSel, modeTag, state.npr_ctrl] = choose_phi_for_current_round_local(state.npr_ctrl);

    Ein = total_energy_pJ(state.field.fields, state.dt_ps);
    walkBefore = compute_npr_walk_local(state);
    optsApply = opts;
    optsApply.phi_at_ref = phiSel;
    optsApply.verbose = false;
    [state.field.fields, nprDiag] = npr_stage_adaptive(state.field.fields, optsApply);
    walkAfter = compute_npr_walk_local(state);
    Eout = total_energy_pJ(state.field.fields, state.dt_ps);
    transRatio = Eout / max(Ein, eps);

    state.npr_ctrl.last_phi = phiSel;
    state.npr_ctrl.last_transmission = transRatio;
    state.npr_ctrl.last_rt = state.rt;
    state.npr_ctrl.last_mode = modeTag;

    state = write_npr_logs_local(state, phiSel, state.npr_ctrl.last_trial_score, transRatio, state.npr_ctrl.locked, nprDiag, walkBefore, walkAfter);

    if should_log_npr_local(state.rt, project, ctrlCfg, improvedPrev)
        fprintf(['[NPR-AUTO] rt=%d | mode=%s | ctrl/pi=%.4f | delta/pi=%.4f | ' ...
                 'trial=%.3f | trans=%.3f | bestCtrl/pi=%.4f | bestG=%.3f | locked=%d\n'], ...
            state.rt, modeTag, phiSel/pi, state.npr_ctrl.delta/pi, ...
            state.npr_ctrl.last_trial_score, transRatio, ...
            state.npr_ctrl.best_phi/pi, state.npr_ctrl.best_global_score, state.npr_ctrl.locked);
        drawnow;
    end
end

function cfg = get_control_cfg_local(opts)
    cfg = struct( ...
        'enabled', false, ...
        'dwell_rounds', 4, ...
        'initial_delta', 0.16*pi, ...
        'min_delta', 0.02*pi, ...
        'delta_shrink', 0.70, ...
        'phase_min', 0.25*pi, ...
        'phase_max', 1.35*pi, ...
        'improvement_tol', 0.04, ...
        'global_improvement_tol', 1e-3, ...
        'freeze_win', 8, ...
        'freeze_fix', 0.25, ...
        'freeze_spec', 0.03, ...
        'max_stall_cycles', 4, ...
        'verbose', false);

    if isfield(opts, 'control') && isstruct(opts.control)
        cfg = merge_struct_local(cfg, opts.control);
    end
end

function ctrl = init_controller_local(opts, cfg)
    ctrl = struct();
    ctrl.controller_type = 'window_perturb_observe';
    ctrl.cfg = cfg;
    ctrl.center_phi = clamp_phi_local(opts.phi_at_ref, cfg);
    ctrl.current_phi = ctrl.center_phi;
    ctrl.delta = cfg.initial_delta;
    ctrl.best_phi = ctrl.center_phi;
    ctrl.best_global_score = -Inf;
    ctrl.last_phi = ctrl.center_phi;
    ctrl.last_transmission = NaN;
    ctrl.last_rt = 0;
    ctrl.last_mode = 'init';
    ctrl.last_trial_score = NaN;
    ctrl.last_trial_fix = NaN;
    ctrl.last_trial_spec = NaN;
    ctrl.trial_mode = 'center';
    ctrl.trial_results = empty_trial_results_local();
    ctrl.window_scores = [];
    ctrl.window_fix = [];
    ctrl.window_spec = [];
    ctrl.window_rts = [];
    ctrl.processed_prev_rt = 0;
    ctrl.locked = false;
    ctrl.stall_cycles = 0;
end

function [state, ctrl, improved] = ingest_previous_round_local(state, ctrl)
    improved = false;
    prevRt = state.rt - 1;
    if prevRt < 1 || prevRt <= ctrl.processed_prev_rt
        return;
    end

    Eout = safe_log_value_local(state.logs, 'EportLog', prevRt);
    FixA = safe_log_value_local(state.logs, 'FixRes', prevRt);
    Dspec = safe_log_value_local(state.logs, 'Dspec', prevRt);
    frac = safe_log_row_local(state.logs, 'FracLog', prevRt);
    scorePrev = global_round_score_local(Eout, FixA, Dspec, frac);

    if isfield(state.logs, 'NPRGlobalScoreLog') && numel(state.logs.NPRGlobalScoreLog) >= prevRt
        state.logs.NPRGlobalScoreLog(prevRt) = scorePrev;
    end

    if isfinite(scorePrev) && (scorePrev > ctrl.best_global_score + ctrl.cfg.global_improvement_tol)
        ctrl.best_global_score = scorePrev;
        if isfinite(ctrl.last_phi)
            ctrl.best_phi = ctrl.last_phi;
        end
        improved = true;
    end

    if ctrl.locked
        if isfield(state.logs, 'NPRLocalScoreLog') && numel(state.logs.NPRLocalScoreLog) >= prevRt
            state.logs.NPRLocalScoreLog(prevRt) = ctrl.last_trial_score;
        end
        ctrl.processed_prev_rt = prevRt;
        return;
    end

    ctrl.window_scores(end+1,1) = scorePrev;
    ctrl.window_fix(end+1,1) = FixA;
    ctrl.window_spec(end+1,1) = Dspec;
    ctrl.window_rts(end+1,1) = prevRt;

    if numel(ctrl.window_scores) >= ctrl.cfg.dwell_rounds
        trialScore = mean(ctrl.window_scores(isfinite(ctrl.window_scores)), 'omitnan');
        trialFix = mean(ctrl.window_fix(isfinite(ctrl.window_fix)), 'omitnan');
        trialSpec = mean(ctrl.window_spec(isfinite(ctrl.window_spec)), 'omitnan');

        if isempty(trialScore) || ~isfinite(trialScore)
            trialScore = NaN;
        end
        if isempty(trialFix) || ~isfinite(trialFix)
            trialFix = NaN;
        end
        if isempty(trialSpec) || ~isfinite(trialSpec)
            trialSpec = NaN;
        end

        ctrl.last_trial_score = trialScore;
        ctrl.last_trial_fix = trialFix;
        ctrl.last_trial_spec = trialSpec;

        if isfield(state.logs, 'NPRLocalScoreLog')
            idx = ctrl.window_rts;
            idx = idx(idx >= 1 & idx <= numel(state.logs.NPRLocalScoreLog));
            state.logs.NPRLocalScoreLog(idx) = trialScore;
        end

        [ctrl, improved2] = finalize_trial_local(ctrl);
        improved = improved || improved2;

        ctrl.window_scores = [];
        ctrl.window_fix = [];
        ctrl.window_spec = [];
        ctrl.window_rts = [];
    end

    ctrl.processed_prev_rt = prevRt;
end

function [phiSel, modeTag, ctrl] = choose_phi_for_current_round_local(ctrl)
    if ctrl.locked
        phiSel = ctrl.center_phi;
        modeTag = 'locked';
    else
        phiSel = clamp_phi_local(ctrl.current_phi, ctrl.cfg);
        ctrl.current_phi = phiSel;
        modeTag = ['hold-' ctrl.trial_mode];
    end
end

function [ctrl, improved] = finalize_trial_local(ctrl)
    improved = false;
    mode = ctrl.trial_mode;

    ctrl.trial_results.(mode).phi = ctrl.current_phi;
    ctrl.trial_results.(mode).score = ctrl.last_trial_score;
    ctrl.trial_results.(mode).fix = ctrl.last_trial_fix;
    ctrl.trial_results.(mode).spec = ctrl.last_trial_spec;

    switch mode
        case 'center'
            ctrl.trial_mode = 'plus';
            ctrl.current_phi = clamp_phi_local(ctrl.center_phi + ctrl.delta, ctrl.cfg);
            return;
        case 'plus'
            ctrl.trial_mode = 'minus';
            ctrl.current_phi = clamp_phi_local(ctrl.center_phi - ctrl.delta, ctrl.cfg);
            return;
        case 'minus'
            % fall through and evaluate the perturb-observe cycle
    end

    centerScore = ctrl.trial_results.center.score;
    plusScore = ctrl.trial_results.plus.score;
    minusScore = ctrl.trial_results.minus.score;
    phiCenter = ctrl.trial_results.center.phi;
    phiPlus = ctrl.trial_results.plus.phi;
    phiMinus = ctrl.trial_results.minus.phi;

    scores = [centerScore, plusScore, minusScore];
    phis = [phiCenter, phiPlus, phiMinus];
    [bestScore, idxBest] = max(scores);

    if isfinite(bestScore) && (bestScore > ctrl.best_global_score + ctrl.cfg.global_improvement_tol)
        ctrl.best_global_score = bestScore;
        ctrl.best_phi = phis(idxBest);
        improved = true;
    end

    if isfinite(bestScore) && isfinite(centerScore) && (bestScore > centerScore + ctrl.cfg.improvement_tol)
        ctrl.center_phi = clamp_phi_local(phis(idxBest), ctrl.cfg);
        ctrl.stall_cycles = 0;
    else
        ctrl.delta = max(ctrl.delta * ctrl.cfg.delta_shrink, ctrl.cfg.min_delta);
        ctrl.stall_cycles = ctrl.stall_cycles + 1;
    end

    ctrl.current_phi = ctrl.center_phi;
    ctrl.trial_mode = 'center';
    ctrl.trial_results = empty_trial_results_local();

    if ctrl.delta <= ctrl.cfg.min_delta
        if isfinite(ctrl.last_trial_fix) && isfinite(ctrl.last_trial_spec) && ...
                ctrl.last_trial_fix < ctrl.cfg.freeze_fix && ctrl.last_trial_spec < ctrl.cfg.freeze_spec
            ctrl.locked = true;
            ctrl.current_phi = ctrl.center_phi;
        elseif ctrl.stall_cycles >= ctrl.cfg.max_stall_cycles && isfinite(ctrl.best_phi)
            ctrl.center_phi = clamp_phi_local(ctrl.best_phi, ctrl.cfg);
            ctrl.current_phi = ctrl.center_phi;
        end
    end
end

function T = empty_trial_results_local()
    emptyOne = struct('phi', NaN, 'score', NaN, 'fix', NaN, 'spec', NaN);
    T = struct('center', emptyOne, 'plus', emptyOne, 'minus', emptyOne);
end

function phi = clamp_phi_local(phi, cfg)
    phi = min(max(phi, cfg.phase_min), cfg.phase_max);
end

function score = global_round_score_local(Eout, FixA, Dspec, frac)
    if ~(isfinite(Eout) && Eout > 0)
        score = NaN;
        return;
    end

    frac = double(frac(:));
    frac = frac(isfinite(frac) & frac >= 0);
    if isempty(frac)
        entropyN = 0;
    else
        frac = frac / max(sum(frac), eps);
        entropyN = -sum(frac .* log(max(frac, eps))) / max(log(numel(frac)), eps);
    end

    fixTerm = 0;
    if isfinite(FixA)
        fixTerm = min(FixA, 2.5);
    end
    specTerm = 0;
    if isfinite(Dspec)
        specTerm = min(Dspec, 1.0);
    end

    score = 0.45 * log10(max(Eout, 1e-12)) - 1.35 * fixTerm - 0.90 * specTerm + 0.30 * entropyN;
end

function state = write_npr_logs_local(state, phiSel, localScore, transRatio, locked, nprDiag, walkBefore, walkAfter)
    rt = state.rt;
    if ~isfield(state, 'logs') || isempty(rt) || rt < 1
        return;
    end

    if isfield(state.logs, 'NPRPhiLog') && numel(state.logs.NPRPhiLog) >= rt
        state.logs.NPRPhiLog(rt) = phiSel;
    end
    if isfield(state.logs, 'NPRLocalScoreLog') && numel(state.logs.NPRLocalScoreLog) >= rt
        state.logs.NPRLocalScoreLog(rt) = localScore;
    end
    if isfield(state.logs, 'NPRTransmissionLog') && numel(state.logs.NPRTransmissionLog) >= rt
        state.logs.NPRTransmissionLog(rt) = transRatio;
    end
    if locked && isfield(state.logs, 'NPRGlobalScoreLog') && numel(state.logs.NPRGlobalScoreLog) >= rt ...
            && ~isfinite(state.logs.NPRGlobalScoreLog(rt))
        state.logs.NPRGlobalScoreLog(rt) = state.npr_ctrl.best_global_score;
    end

    if nargin >= 6
        state = write_npr_diag_logs_local(state, rt, nprDiag);
    end
    if nargin >= 8
        state = write_npr_walk_logs_local(state, rt, walkBefore, walkAfter);
    end
end

function walk = compute_npr_walk_local(state)
    walk = struct();
    if ~isfield(state, 'field') || ~isfield(state.field, 'fields') || isempty(state.field.fields)
        return;
    end
    try
        walk = modal_effective_walkoff_ps(state.field.fields, state.dt_ps, ...
            'GateFrac', 0.20, 'LobeFrac', 0.50, 'MinEnergyFraction', 1e-3);
    catch ME
        warning('NPR:walkoffDiagnosticFailed', ...
            'Unable to compute NPR walk-off diagnostic at rt=%d: %s', state.rt, ME.message);
        walk = struct();
    end
end

function state = write_npr_walk_logs_local(state, rt, walkBefore, walkAfter)
    if isempty(walkBefore) || ~isstruct(walkBefore)
        walkBefore = struct();
    end
    if isempty(walkAfter) || ~isstruct(walkAfter)
        walkAfter = struct();
    end

    state = write_walk_row_local(state, 'NPRDelayBeforeLog_ps', rt, walkBefore);
    state = write_walk_row_local(state, 'NPRDelayAfterLog_ps', rt, walkAfter);
    state = write_walk_scalar_local(state, 'NPRWalkRMSBefore_ps', rt, walkBefore, 'weighted_rms_ps');
    state = write_walk_scalar_local(state, 'NPRWalkRMSAfter_ps', rt, walkAfter, 'weighted_rms_ps');
    state = write_walk_scalar_local(state, 'NPRWalkSpreadBefore_ps', rt, walkBefore, 'spread_ps');
    state = write_walk_scalar_local(state, 'NPRWalkSpreadAfter_ps', rt, walkAfter, 'spread_ps');
end

function state = write_walk_row_local(state, logName, rt, walk)
    if ~isfield(state.logs, logName)
        return;
    end
    if ~isfield(walk, 'delay_ps') || isempty(walk.delay_ps)
        return;
    end
    A = state.logs.(logName);
    if size(A, 1) < rt
        return;
    end
    row = nan(1, size(A, 2));
    v = double(walk.delay_ps(:)).';
    n = min(numel(v), numel(row));
    row(1:n) = v(1:n);
    A(rt, :) = row;
    state.logs.(logName) = A;
end

function state = write_walk_scalar_local(state, logName, rt, walk, fieldName)
    if ~isfield(state.logs, logName)
        return;
    end
    if ~isfield(walk, fieldName) || isempty(walk.(fieldName))
        return;
    end
    A = state.logs.(logName);
    if numel(A) < rt
        return;
    end
    A(rt) = double(walk.(fieldName)(1));
    state.logs.(logName) = A;
end

function state = write_npr_diag_logs_local(state, rt, nprDiag)
    if isempty(nprDiag) || ~isstruct(nprDiag)
        return;
    end
    if ~isfield(state, 'Mused') || isempty(state.Mused)
        return;
    end
    M = state.Mused;

    state = write_diag_row_local(state, 'NPRModeTransLog', rt, nprDiag, 'mode_transmission', M);
    state = write_diag_row_local(state, 'NPRPhiNLMedLog', rt, nprDiag, 'phi_nl_median', M);
    state = write_diag_row_local(state, 'NPRPhiNLP90Log', rt, nprDiag, 'phi_nl_p90', M);
    state = write_diag_row_local(state, 'NPRPhiSPMMeanLog', rt, nprDiag, 'phi_spm_mean', M);
    state = write_diag_row_local(state, 'NPRPhiXPMMeanLog', rt, nprDiag, 'phi_xpm_mean', M);
    state = write_diag_row_local(state, 'NPRXPMRatioLog', rt, nprDiag, 'xpm_to_spm_ratio', M);
end

function state = write_diag_row_local(state, logName, rt, diagStruct, fieldName, M)
    if ~isfield(state.logs, logName)
        return;
    end
    logMat = state.logs.(logName);
    if size(logMat,1) < rt
        return;
    end
    row = nan(1, M);
    if isfield(diagStruct, fieldName) && ~isempty(diagStruct.(fieldName))
        v = double(diagStruct.(fieldName)(:)).';
        n = min(numel(v), M);
        row(1:n) = v(1:n);
    end
    logMat(rt, 1:M) = row;
    state.logs.(logName) = logMat;
end

function tf = should_log_npr_local(rt, project, cfg, improvedPrev)
    if ~project.verbose
        tf = false;
        return;
    end
    if isfield(cfg, 'verbose') && cfg.verbose
        tf = true;
        return;
    end

    stride = 10;
    if isfield(project, 'runtime') && isfield(project.runtime, 'log_stride') && ~isempty(project.runtime.log_stride)
        stride = max(1, round(double(project.runtime.log_stride)));
    end
    tf = (rt == 1) || improvedPrev || (mod(rt, stride) == 0);
end

function val = safe_log_value_local(logs, name, idx)
    val = NaN;
    if isfield(logs, name) && numel(logs.(name)) >= idx
        val = logs.(name)(idx);
    end
end

function row = safe_log_row_local(logs, name, idx)
    row = [];
    if isfield(logs, name) && size(logs.(name), 1) >= idx
        row = logs.(name)(idx, :);
    end
end

function A = merge_struct_local(A, B)
    names = fieldnames(B);
    for k = 1:numel(names)
        key = names{k};
        if isstruct(B.(key)) && isfield(A, key) && isstruct(A.(key))
            A.(key) = merge_struct_local(A.(key), B.(key));
        else
            A.(key) = B.(key);
        end
    end
end
