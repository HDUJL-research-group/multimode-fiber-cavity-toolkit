function state = el_splice_s2e(state, model, project)
%EL_SPLICE_S2E Inject the SMF field back into the gain-fiber modal basis.

    Ein = total_energy_pJ(state.field.fields, state.dt_ps);
    state.field.fields = apply_splice(state.field.fields, model.smf.T_S2E);
    Eout = total_energy_pJ(state.field.fields, state.dt_ps);
    if isfield(state, 'logs') && isfield(state.logs, 'SMFInjectRatio')
        state.logs.SMFInjectRatio(state.rt) = safe_ratio(Eout, Ein);
    end

    if should_log_rt(state.rt, project)
        fprintf('[Splice S->E] ratio=%.3e\n', safe_ratio(Eout, Ein));
        if local_should_log_mode_fraction(project, model)
            frac = local_mode_fraction(state.field.fields, state.dt_ps);
            fprintf('[Splice S->E] reinjected EYDF mode fractions: %s\n', local_format_fraction_line(frac));
        end
    end
end

function tf = local_should_log_mode_fraction(project, model)
    tf = isfield(project, 'smf') && isstruct(project.smf) && ...
        isfield(project.smf, 'log_reinject_mode_fraction') && ...
        logical(project.smf.log_reinject_mode_fraction);
    if nargin >= 2 && isfield(model, 'smf') && isstruct(model.smf) && ...
            isfield(model.smf, 'projection_cfg') && isstruct(model.smf.projection_cfg) && ...
            isfield(model.smf.projection_cfg, 'log_reinject_mode_fraction')
        tf = logical(model.smf.projection_cfg.log_reinject_mode_fraction);
    end
end

function frac = local_mode_fraction(U, dt_ps)
    Em = per_mode_energy_pJ(U, dt_ps);
    Em = double(Em(:)).';
    Esum = sum(Em);
    if isfinite(Esum) && Esum > 0
        frac = Em ./ Esum;
    else
        frac = nan(size(Em));
    end
end

function s = local_format_fraction_line(frac)
    if isempty(frac)
        s = '[]';
        return;
    end

    parts = cell(1, numel(frac));
    for k = 1:numel(frac)
        parts{k} = sprintf('m%d=%.2f%%', k, 100 * frac(k));
    end
    s = strjoin(parts, ', ');
end
