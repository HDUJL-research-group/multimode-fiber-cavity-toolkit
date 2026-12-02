function state = el_splice_g2s(state, model, project)
%EL_SPLICE_G2S Project multimode field into the SMF fundamental mode.

    Ein = total_energy_pJ(state.field.fields, state.dt_ps);
    state.field.fields = apply_splice(state.field.fields, model.smf.T_G2S);
    Eout = total_energy_pJ(state.field.fields, state.dt_ps);
    if isfield(state, 'logs') && isfield(state.logs, 'SMFCaptureRatio')
        state.logs.SMFCaptureRatio(state.rt) = safe_ratio(Eout, Ein);
    end

    if should_log_rt(state.rt, project)
        fprintf('[Splice G->S] ratio=%.3e\n', safe_ratio(Eout, Ein));
    end
end
