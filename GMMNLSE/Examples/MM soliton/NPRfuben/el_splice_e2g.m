function state = el_splice_e2g(state, model, project)
    Ein = total_energy_pJ(state.field.fields, state.dt_ps);
    state.field.fields = apply_splice(state.field.fields, model.splice.T_E2G);
    Eout = total_energy_pJ(state.field.fields, state.dt_ps);
    if should_log_rt(state.rt, project)
        fprintf('[Splice E->G] ratio=%.3e\n', safe_ratio(Eout, Ein));
    end
end
