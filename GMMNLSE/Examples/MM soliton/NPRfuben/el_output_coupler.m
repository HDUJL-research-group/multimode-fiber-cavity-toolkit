function state = el_output_coupler(state, ~, project)
    Ein = total_energy_pJ(state.field.fields, state.dt_ps);

    frac_port = project.OC_ratio;
    frac_cavity = 1 - frac_port;

    Uin = state.field.fields;
    Uport = sqrt(frac_port) * Uin;
    Ucav  = sqrt(frac_cavity) * Uin;

    state.U_port = Uport;
    state.field.fields = Ucav;

    E_cavity = total_energy_pJ(Ucav, state.dt_ps);
    E_port   = total_energy_pJ(Uport, state.dt_ps);

    if should_log_rt(state.rt, project)
        fprintf('[OC] rt=%d: Ein=%.3e pJ, E_cavity=%.3e pJ, E_port=%.3e pJ, frac_cavity=%.3e\n', ...
            state.rt, Ein, E_cavity, E_port, safe_ratio(E_cavity, Ein));
    end
end