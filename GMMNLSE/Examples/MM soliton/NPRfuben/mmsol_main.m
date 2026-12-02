function results = mmsol_main(userCfg)
%MMSOL_MAIN Rebuilt pipeline-style multimode soliton cavity solver.

    if nargin < 1 || isempty(userCfg)
        userCfg = struct();
    end

    project = default_project_config(userCfg);

    if project.use_gpu || getf(project.runtime, 'gain_gpu', false)
        error('NPR:CpuOnly', 'This toolkit bundles the CPU solver. Set use_gpu and runtime.gain_gpu to false.');
    end
    if project.save.enabled
        assert(strlength(string(project.save.filename)) > 0, ...
            'NPR:MissingOutputFile', 'Provide cfg.save.filename when enabling result saving.');
    end

    add_project_paths(project.paths);

    if project.verbose
        fprintf('[Project] root: %s\n', project.paths.root);
        fprintf('[Config] Nt=%d | window=%.2f ps | tfwhm=%.2f ps | E0=%.3f nJ | wantModes=%d | precision=%s\n', ...
            project.Nt, project.time_window_ps, project.tfwhm_ps, project.E_nJ, ...
            project.num_modes_want, project.precision);
    end

    [project, model] = build_model(project);
    state = init_state(project, model);
    cavity = build_cavity(project, model);
    [results, state] = run_solver(project, model, state, cavity);

    if project.save.enabled
        results.Filter_center_locked_nm = state.filter_center_locked_nm;
        save(project.save.filename, 'results', '-v7.3');
        if project.verbose
            fprintf('[SAVE] results -> %s\n', project.save.filename);
        end
    end
end
