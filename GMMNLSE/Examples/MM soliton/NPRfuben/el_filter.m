function state = el_filter(state, model, project)
%EL_FILTER Apply cavity spectral filtering with warm->run ramp.
%
% 修复：
%   1) 不再在 warm 结束后一步硬切换
%   2) 支持对 FWHM / IL / mode_atten / eq_eta 做线性渐变
%   3) ramp 期间可以继续 auto_align，减小 breathing

    if local_filter_disabled(project)
        if should_log_rt(state.rt, project)
            fprintf('[Filter] disabled -> bypass spectral filtering.\n');
        end
        return;
    end

    [filter_par, phaseTag] = select_filter_params_local(project, state.rt);
    filter_par.verbose = should_log_rt(state.rt, project);

    E_before_total = total_energy_pJ(state.field.fields, state.dt_ps);
    E_before_modes = per_mode_energy_pJ(state.field.fields, state.dt_ps);

    [state.field.fields, filter_par, state.filter_center_locked_nm] = apply_filter_stage( ...
        state.field.fields, model.sim0.f0, state.dt_ps, filter_par, project.filter.warm, state.filter_center_locked_nm);

    E_after_total = total_energy_pJ(state.field.fields, state.dt_ps);
    E_after_modes = per_mode_energy_pJ(state.field.fields, state.dt_ps);

    state = local_store_filter_modal_logs(state, E_before_modes, E_after_modes);

    if should_log_rt(state.rt, project)
        fprintf('[Filter:%s] type=%s | total ratio=%.3e | center=%.2f nm | FWHM=%.2f nm | IL=%.2f dB\n', ...
            phaseTag, char(string(getf(filter_par, 'type', 'bandpass'))), ...
            safe_ratio(E_after_total, E_before_total), ...
            getf(filter_par, 'center_nm', NaN), getf(filter_par, 'FWHM_nm', NaN), ...
            getf(filter_par, 'IL_dB', 0));
        print_mode_fraction_change(E_before_modes, E_after_modes);
    end
end

function state = local_store_filter_modal_logs(state, E_before_modes, E_after_modes)
    if ~isfield(state, 'logs') || isempty(state.logs) || ~isfield(state, 'rt') || state.rt < 1
        return;
    end

    rt = state.rt;
    E_before_modes = double(gather_if_needed(E_before_modes(:).'));
    E_after_modes = double(gather_if_needed(E_after_modes(:).'));
    n = min(numel(E_before_modes), numel(E_after_modes));
    if n < 1
        return;
    end

    E_before_modes = E_before_modes(1:n);
    E_after_modes = E_after_modes(1:n);
    E_rej_modes = max(E_before_modes - E_after_modes, 0);
    E_rej_total = sum(E_rej_modes);

    if isfield(state.logs, 'FilterEinModeLog_pJ')
        state.logs.FilterEinModeLog_pJ(rt, 1:n) = E_before_modes;
    end
    if isfield(state.logs, 'FilterEoutModeLog_pJ')
        state.logs.FilterEoutModeLog_pJ(rt, 1:n) = E_after_modes;
    end
    if isfield(state.logs, 'FilterRejectedModeLog_pJ')
        state.logs.FilterRejectedModeLog_pJ(rt, 1:n) = E_rej_modes;
    end
    if isfield(state.logs, 'FilterRejectedFracLog') && E_rej_total > 0
        state.logs.FilterRejectedFracLog(rt, 1:n) = E_rej_modes ./ E_rej_total;
    end
    if isfield(state.logs, 'FilterModeLossRatioLog')
        state.logs.FilterModeLossRatioLog(rt, 1:n) = E_rej_modes ./ max(E_before_modes, eps);
    end
    if isfield(state.logs, 'FilterRejectedGroupLog') && E_rej_total > 0
        homRej = sum(E_rej_modes(2:end));
        state.logs.FilterRejectedGroupLog(rt, :) = [E_rej_modes(1), homRej] ./ E_rej_total;
    end
end

function tf = local_filter_disabled(project)
    tf = isfield(project, 'filter') && isstruct(project.filter) && ...
         isfield(project.filter, 'enabled') && ~logical(project.filter.enabled);
end

function [par, tag] = select_filter_params_local(project, rt)
    warmPar = project.filter.warm;
    runPar  = project.filter.run;
    Nwarm   = 0;
    if isfield(project, 'warm') && isfield(project.warm, 'N_warm')
        Nwarm = project.warm.N_warm;
    end

    trans = struct('enabled', false, 'ramp_rt', 0, ...
                   'keep_auto_align_during_ramp', true, ...
                   'lock_center_after_ramp', true, ...
                   'print_transition', true);
    if isfield(project.filter, 'transition') && isstruct(project.filter.transition)
        trans = merge_struct_local(trans, project.filter.transition);
    end

    if project.warm.enable_seed && rt <= Nwarm
        par = warmPar;
        tag = 'warm';
        return;
    end

    if trans.enabled && trans.ramp_rt > 0 && rt > Nwarm && rt <= (Nwarm + trans.ramp_rt)
        alpha = (rt - Nwarm) / trans.ramp_rt;
        alpha = min(max(alpha, 0), 1);

        par = blend_filter_struct_local(warmPar, runPar, alpha);
        if trans.keep_auto_align_during_ramp
            par.auto_align = true;
        else
            par.auto_align = runPar.auto_align;
        end

        if trans.print_transition && should_log_rt(rt, project)
            fprintf('[Filter transition] rt=%d | alpha=%.3f | warm->run ramp\n', rt, alpha);
            drawnow;
        end

        tag = sprintf('ramp %.2f', alpha);
        return;
    end

    par = runPar;
    if trans.lock_center_after_ramp
        par.auto_align = false;
    end
    tag = 'run';
end

function out = blend_filter_struct_local(a, b, alpha)
    out = b;

    out.type = get_or_default_local(b, 'type', get_or_default_local(a, 'type', 'bandpass'));
    if isfield(a, 'center_nm') && isfield(b, 'center_nm') && ~isempty(a.center_nm) && ~isempty(b.center_nm)
        out.center_nm = linear_blend_local(a.center_nm, b.center_nm, alpha);
    else
        out.center_nm = get_or_default_local(b, 'center_nm', get_or_default_local(a, 'center_nm', NaN));
    end
    if isfield(a, 'FWHM_nm') && isfield(b, 'FWHM_nm') && ~isempty(a.FWHM_nm) && ~isempty(b.FWHM_nm)
        out.FWHM_nm = linear_blend_local(a.FWHM_nm, b.FWHM_nm, alpha);
    else
        out.FWHM_nm = get_or_default_local(b, 'FWHM_nm', get_or_default_local(a, 'FWHM_nm', []));
    end
    out.order = get_or_default_local(b, 'order', get_or_default_local(a, 'order', 1));
    out.IL_dB = linear_blend_local(get_or_default_local(a, 'IL_dB', 0), ...
                                   get_or_default_local(b, 'IL_dB', 0), alpha);

    aMode = get_or_default_local(a, 'mode_atten_dB', 0);
    bMode = get_or_default_local(b, 'mode_atten_dB', 0);
    va = fit_len_local(aMode, max(numel(aMode), numel(bMode)));
    vb = fit_len_local(bMode, max(numel(aMode), numel(bMode)));
    out.mode_atten_dB = linear_blend_local(va, vb, alpha);

    out.verbose = get_or_default_local(b, 'verbose', true);
    out.mode_equalize_frac = get_or_default_local(b, 'mode_equalize_frac', []);
    out.eq_eta = linear_blend_local(get_or_default_local(a,'eq_eta',0.0), ...
                                    get_or_default_local(b,'eq_eta',0.0), alpha);
    out.mode_maxAtten_dB = get_or_default_local(b, 'mode_maxAtten_dB', 12);
    out.auto_align = get_or_default_local(b, 'auto_align', false);
end

function v = linear_blend_local(a, b, alpha)
    v = (1-alpha) .* a + alpha .* b;
end

function v = fit_len_local(v, n)
    if isempty(v)
        v = zeros(1, n);
        return;
    end
    v = double(v(:)).';
    if numel(v) < n
        v = [v repmat(v(end), 1, n-numel(v))];
    else
        v = v(1:n);
    end
end

function S = merge_struct_local(S, T)
    f = fieldnames(T);
    for k = 1:numel(f)
        key = f{k};
        S.(key) = T.(key);
    end
end

function v = get_or_default_local(S, fieldName, defaultValue)
    if isfield(S, fieldName) && ~isempty(S.(fieldName))
        v = S.(fieldName);
    else
        v = defaultValue;
    end
end
