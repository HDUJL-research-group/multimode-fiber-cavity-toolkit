function state = el_splice_g2e(state, model, project)
%EL_SPLICE_G2E Apply G->E splice and report true energy ratio.

    Ein = total_energy_pJ(state.field.fields, state.dt_ps);

    state.field.fields = apply_splice(state.field.fields, model.splice.T_G2E);

    Eout = total_energy_pJ(state.field.fields, state.dt_ps);

    if should_log_rt(state.rt, project)
        fprintf('[Splice G->E] ratio=%.3e\n', safe_ratio(Eout, Ein));
    end
end
