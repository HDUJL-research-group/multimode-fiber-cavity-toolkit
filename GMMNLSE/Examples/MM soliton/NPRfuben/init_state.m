function state = init_state(project, model)
%INIT_STATE Build initial cavity state.
% 核心原则：
%   fields_cpu = 唯一权威状态
%   fields     = 当前段的工作副本（CPU/GPU）

    Mused = project.num_modes_used;
    sim0 = model.sim0;

    w0 = ones(1, Mused);
    w0 = w0 / sqrt(sum(abs(w0).^2));

    field = build_MMsech(project.tfwhm_ps, project.time_window_ps, project.E_nJ, ...
        Mused, project.Nt, {'ifft',0}, w0, 0);

    U0 = complex(double(field.fields(:,1:Mused)));
    U0 = apply_init_override_local(U0, project, Mused);
    U0 = apply_seed_local(U0, project, Mused);

    field.fields_cpu = U0;
    field.dt = double(field.dt);

    if isfield(sim0, 'gpu_yes') && sim0.gpu_yes
        if strcmpi(sim0.precision, 'single')
            field.fields = gpuArray(single(field.fields_cpu));
            field.fields_cpu = single(field.fields_cpu);
        else
            field.fields = gpuArray(double(field.fields_cpu));
            field.fields_cpu = double(field.fields_cpu);
        end
    else
        if strcmpi(sim0.precision, 'single')
            field.fields_cpu = single(field.fields_cpu);
        else
            field.fields_cpu = double(field.fields_cpu);
        end
        field.fields = field.fields_cpu;
    end

    Nt = size(field.fields_cpu,1);
    dt_ps = double(field.dt);
    t_ps = ((-Nt/2):(Nt/2-1)).' * dt_ps;

    state = struct();
    state.field = field;
    state.dt_ps = dt_ps;
    state.t_ps = t_ps;
    state.Nt = Nt;
    state.Mused = Mused;
    state.rt = 0;
    state.port_last = [];
    state.filter_center_locked_nm = [];
    state.Uprev_OC = [];
    state.Sprev = [];
    state.gain_saved_data = [];
    state.npr_ctrl = [];
    state.segment_history = struct();
    state.round = [];
    state.output_snapshots = cell(project.maxRT,1);
    state.output_snapshot_rt = nan(project.maxRT,1);

    state.logs = struct();
    state.logs.Elog          = nan(project.maxRT,1);
    state.logs.CenterLog     = nan(project.maxRT,Mused);
    state.logs.EportLog      = nan(project.maxRT,1);
    state.logs.FracLog       = nan(project.maxRT,Mused);

    % FixRes 统一定义为 time+phase aligned residual
    state.logs.FixRes        = nan(project.maxRT,1);
    state.logs.FixRes_raw    = nan(project.maxRT,1);
    state.logs.FixRes_phase  = nan(project.maxRT,1);
    state.logs.FixShift      = nan(project.maxRT,1);

    state.logs.Dspec         = nan(project.maxRT,1);
    state.logs.WalkRMS       = nan(project.maxRT,1);
    state.logs.SMFCaptureRatio = nan(project.maxRT,1);
    state.logs.SMFInjectRatio  = nan(project.maxRT,1);
    state.logs.NPRPhiLog       = nan(project.maxRT,1);
    state.logs.NPRLocalScoreLog = nan(project.maxRT,1);
    state.logs.NPRGlobalScoreLog = nan(project.maxRT,1);
    state.logs.NPRTransmissionLog = nan(project.maxRT,1);
    state.logs.NPRModeTransLog   = nan(project.maxRT, Mused);
    state.logs.NPRPhiNLMedLog    = nan(project.maxRT, Mused);
    state.logs.NPRPhiNLP90Log    = nan(project.maxRT, Mused);
    state.logs.NPRPhiSPMMeanLog  = nan(project.maxRT, Mused);
    state.logs.NPRPhiXPMMeanLog  = nan(project.maxRT, Mused);
    state.logs.NPRXPMRatioLog    = nan(project.maxRT, Mused);
    state.logs.NPRDelayBeforeLog_ps = nan(project.maxRT, Mused);
    state.logs.NPRDelayAfterLog_ps  = nan(project.maxRT, Mused);
    state.logs.NPRWalkRMSBefore_ps  = nan(project.maxRT, 1);
    state.logs.NPRWalkRMSAfter_ps   = nan(project.maxRT, 1);
    state.logs.NPRWalkSpreadBefore_ps = nan(project.maxRT, 1);
    state.logs.NPRWalkSpreadAfter_ps  = nan(project.maxRT, 1);
    state.logs.FilterEinModeLog_pJ      = nan(project.maxRT, Mused);
    state.logs.FilterEoutModeLog_pJ     = nan(project.maxRT, Mused);
    state.logs.FilterRejectedModeLog_pJ = nan(project.maxRT, Mused);
    state.logs.FilterRejectedFracLog    = nan(project.maxRT, Mused);
    state.logs.FilterModeLossRatioLog   = nan(project.maxRT, Mused);
    state.logs.FilterRejectedGroupLog   = nan(project.maxRT, 2); % [m1, HOM]

    Nz = numel(project.Znodes_m);
    state.logs.EnodeLog      = nan(project.maxRT, Nz);
    state.logs.CenterNodeLog = nan(project.maxRT, Nz, Mused);
    state.logs.DelayNodeLog  = nan(project.maxRT, Nz, Mused);
end

function U0 = apply_init_override_local(U0, project, Mused)
    if ~isfield(project, 'init') || ~isstruct(project.init)
        return;
    end

    initCfg = project.init;

    if isfield(initCfg, 'field') && ~isempty(initCfg.field)
        Ucand = normalize_init_field_local(initCfg.field, size(U0,1), Mused);
        if ~isempty(Ucand)
            U0 = Ucand;
            return;
        end
    end

    if isfield(initCfg, 'restart_file') && ~isempty(initCfg.restart_file)
        restartFile = char(string(initCfg.restart_file));
        if exist(restartFile, 'file') == 2
            S = load(restartFile);
            Ucand = extract_restart_field_local(S, initCfg, size(U0,1), Mused);
            if ~isempty(Ucand)
                U0 = Ucand;
            end
        end
    end
end

function U0 = apply_seed_local(U0, project, Mused)
    if ~isfield(project, 'init') || ~isstruct(project.init)
        return;
    end

    initCfg = project.init;
    frac = 0.0;
    if isfield(initCfg, 'seed_hom_frac') && ~isempty(initCfg.seed_hom_frac)
        frac = double(initCfg.seed_hom_frac);
    end
    if ~(isfinite(frac) && frac > 0)
        return;
    end

    baseMode = 1;
    if isfield(initCfg, 'seed_base_mode') && ~isempty(initCfg.seed_base_mode)
        baseMode = max(1, min(Mused, round(double(initCfg.seed_base_mode))));
    end

    randomPhase = true;
    if isfield(initCfg, 'seed_random_phase') && ~isempty(initCfg.seed_random_phase)
        randomPhase = logical(initCfg.seed_random_phase);
    end

    keepEnergy = true;
    if isfield(initCfg, 'seed_preserve_total_energy') && ~isempty(initCfg.seed_preserve_total_energy)
        keepEnergy = logical(initCfg.seed_preserve_total_energy);
    end

    U0 = seed_high_order_from_LP01(U0, baseMode, frac, ...
        'random_phase', randomPhase, ...
        'preserve_total_energy', keepEnergy);
end

function U = extract_restart_field_local(S, initCfg, Nt, Mused)
    U = [];
    fieldName = 'U_cavity_final';
    if isfield(initCfg, 'restart_field_name') && ~isempty(initCfg.restart_field_name)
        fieldName = char(string(initCfg.restart_field_name));
    end

    if isfield(S, fieldName)
        U = normalize_init_field_local(S.(fieldName), Nt, Mused);
        if ~isempty(U)
            return;
        end
    end

    if isfield(S, 'results') && isstruct(S.results)
        R = S.results;
        candidates = {fieldName, 'U_cavity_final', 'U_OC_final'};
        for k = 1:numel(candidates)
            fn = candidates{k};
            if isfield(R, fn)
                U = normalize_init_field_local(R.(fn), Nt, Mused);
                if ~isempty(U)
                    return;
                end
            end
        end
    end
end

function U = normalize_init_field_local(Uin, Nt, Mused)
    U = [];
    if isempty(Uin)
        return;
    end
    if isstruct(Uin)
        if isfield(Uin, 'fields')
            Uin = Uin.fields;
        else
            return;
        end
    end
    if isa(Uin, 'gpuArray')
        Uin = gather(Uin);
    end
    if ~isnumeric(Uin)
        return;
    end
    if ndims(Uin) == 3
        Uin = Uin(:,:,end);
    end
    if size(Uin,2) < Mused
        return;
    end
    U = complex(double(Uin(:,1:Mused)));
    if size(U,1) ~= Nt
        U = resize_field_nt_local(U, Nt);
    end
end

function U = resize_field_nt_local(Uin, NtNew)
    NtOld = size(Uin,1);
    if NtOld == NtNew
        U = Uin;
        return;
    end

    F = fftshift(fft(Uin, [], 1), 1);
    M = size(Uin,2);

    if NtNew > NtOld
        padPre = floor((NtNew - NtOld) / 2);
        padPost = NtNew - NtOld - padPre;
        Fnew = [zeros(padPre, M, 'like', F); F; zeros(padPost, M, 'like', F)];
    else
        startIdx = floor((NtOld - NtNew) / 2) + 1;
        stopIdx = startIdx + NtNew - 1;
        Fnew = F(startIdx:stopIdx, :);
    end

    % Preserve the restart-field amplitude when changing only the sample count.
    U = ifft(ifftshift(Fnew, 1), [], 1) * (NtNew / NtOld);
end
