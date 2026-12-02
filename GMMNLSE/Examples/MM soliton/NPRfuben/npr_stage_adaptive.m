function [U, diagOut] = npr_stage_adaptive(U, opts)
%NPR_STAGE_ADAPTIVE NPR stage with scalar fallback and Jones-vector model.
%
% Supported models:
%   opts.model = 'scalar_cosine'  (legacy scalar surrogate)
%   opts.model = 'vector_jones'   (new minimal polarization-aware model)

    if ~isfield(opts, 'model') || isempty(opts.model)
        opts.model = 'scalar_cosine';
    end
    modelName = lower(char(string(opts.model)));

    switch modelName
        case {'off', 'identity', 'none', 'bypass'}
            [U, diagOut] = npr_stage_identity_local(U);
        case 'vector_jones'
            [U, diagOut] = npr_stage_vector_jones_local(U, opts);
        otherwise
            [U, diagOut] = npr_stage_scalar_cosine_local(U, opts);
    end
end

function [U, diag] = npr_stage_identity_local(U)
    [~, M] = size(U);
    diag = init_diag_local(M, 'identity');
    E = sum(abs(U).^2, 1);
    diag.mode_input_energy = E;
    diag.mode_output_energy = E;
    diag.mode_transmission = ones(1, M);
    diag.total_transmission = 1;
end

function [U, diag] = npr_stage_scalar_cosine_local(U, opts)
    [~, M] = size(U);
    Pin = abs(U).^2;
    Ein = sum(Pin, 1);
    diag = init_diag_local(M, 'scalar_cosine');

    if ~isfield(opts,'Tmin'),       opts.Tmin = 0.10; end
    if ~isfield(opts,'Tmax'),       opts.Tmax = 0.95; end
    if ~isfield(opts,'q_percent'),  opts.q_percent = 99; end
    if ~isfield(opts,'phi_at_ref'), opts.phi_at_ref = pi; end
    if ~isfield(opts,'per_mode'),   opts.per_mode = false; end
    if ~isfield(opts,'verbose'),    opts.verbose = false; end

    P = abs(U).^2;

    if opts.per_mode
        ref = percentile_cols(P, opts.q_percent);
        ref(ref <= 0) = eps;
        scale = opts.phi_at_ref ./ ref;

        for m = 1:size(U,2)
            phi = P(:,m) * scale(m);
            T = opts.Tmin + (opts.Tmax - opts.Tmin) * (1 - cos(phi)) / 2;
            T = min(max(T, opts.Tmin), opts.Tmax);

            if opts.verbose
                print_stats_once_local(ref(m), phi, T, sprintf('mode %d', m), 'scalar');
            end

            [phiMed, phiP90, phiMean] = core_phase_stats_local(phi, P(:,m));
            diag.phi_nl_median(m) = phiMed;
            diag.phi_nl_p90(m) = phiP90;
            diag.phi_nl_mean(m) = phiMean;
            diag.phi_spm_mean(m) = phiMean;
            diag.phi_xpm_mean(m) = 0;
            diag.xpm_to_spm_ratio(m) = 0;

            U(:,m) = U(:,m) .* sqrt(T) .* exp(1i*phi);
        end
    else
        Psum = sum(P,2);
        ref = percentile_vec(Psum, opts.q_percent);
        if ref <= 0
            ref = eps;
        end

        scale = opts.phi_at_ref / ref;
        phi = Psum * scale;
        T = opts.Tmin + (opts.Tmax - opts.Tmin) * (1 - cos(phi)) / 2;
        T = min(max(T, opts.Tmin), opts.Tmax);

        if opts.verbose
            print_stats_once_local(ref, phi, T, 'total', 'scalar');
        end

        U = U .* sqrt(T) .* exp(1i*phi);

        for m = 1:M
            [phiMed, phiP90, phiMean] = core_phase_stats_local(phi, P(:,m));
            diag.phi_nl_median(m) = phiMed;
            diag.phi_nl_p90(m) = phiP90;
            diag.phi_nl_mean(m) = phiMean;
            diag.phi_spm_mean(m) = phiMean;
            diag.phi_xpm_mean(m) = 0;
            diag.xpm_to_spm_ratio(m) = 0;
        end
    end

    Pout = abs(U).^2;
    Eout = sum(Pout, 1);
    diag.mode_input_energy = Ein;
    diag.mode_output_energy = Eout;
    diag.mode_transmission = Eout ./ max(Ein, eps);
    diag.total_transmission = sum(Eout) / max(sum(Ein), eps);
end

function [U, diag] = npr_stage_vector_jones_local(U, opts)
    [Nt, M] = size(U);
    diag = init_diag_local(M, 'vector_jones');
    if Nt == 0 || M == 0
        return;
    end

    opts = fill_vector_defaults_local(opts, M);
    Uin = U;
    P = abs(U).^2;
    Psum = sum(P, 2);
    Ein = sum(P, 1);

    if opts.per_mode
        Pref = percentile_cols(P, opts.q_percent);
        Pdrive = P;
    else
        Pref = percentile_vec(Psum, opts.q_percent) * ones(1, M);
        Pdrive = P + opts.xpm_weight * max(Psum - P, 0);
    end
    Pref(~isfinite(Pref) | Pref <= 0) = eps;

    hwpAngle = get_hwp_angle_local(opts);
    qwp1 = waveplate_jones_local(pi/2, opts.qwp1_angle);
    hwp = waveplate_jones_local(pi, hwpAngle);
    qwp2 = waveplate_jones_local(pi/2, opts.qwp2_angle);
    analyzer = analyzer_row_local(opts.analyzer_angle);
    jonesIn = build_input_states_local(opts, M);

    Uout = zeros(size(U), 'like', U);
    Tacc = zeros(Nt, M, 'like', real(U));
    phiAcc = zeros(Nt, M, 'like', real(U));
    xpmDrive = opts.xpm_weight * max(Psum - P, 0);

    for m = 1:M
        EinJones = [jonesIn(1,m) * Uin(:,m), jonesIn(2,m) * Uin(:,m)];

        phiNL = opts.phi_nl_ref * (Pdrive(:,m) ./ Pref(m));
        phiSPM = opts.phi_nl_ref * (P(:,m) ./ Pref(m));
        phiXPM = opts.phi_nl_ref * (xpmDrive(:,m) ./ Pref(m));

        dphi = opts.static_phase_bias + opts.mode_phase_bias(m) + phiNL;
        phiAcc(:,m) = dphi;

        expFast = exp(0.5i * dphi);
        expSlow = exp(-0.5i * dphi);
        Eret = [EinJones(:,1) .* expFast, EinJones(:,2) .* expSlow];

        E1 = apply_jones_local(Eret, qwp1);
        E2 = apply_jones_local(E1, hwp);
        E3 = apply_jones_local(E2, qwp2);
        Upass = E3 * analyzer.';

        Pin = max(abs(U(:,m)).^2, eps);
        Traw = abs(Upass).^2 ./ Pin;
        Traw = clamp01_local(real(Traw));
        Tbounded = opts.Tmin + (opts.Tmax - opts.Tmin) * Traw;
        gainAmp = sqrt(Tbounded ./ max(Traw, eps));

        Uout(:,m) = Upass .* gainAmp;
        Tacc(:,m) = Tbounded;

        [phiMed, phiP90, phiMean] = core_phase_stats_local(phiNL, P(:,m));
        [~, ~, spmMean] = core_phase_stats_local(phiSPM, P(:,m));
        [~, ~, xpmMean] = core_phase_stats_local(phiXPM, P(:,m));
        diag.phi_nl_median(m) = phiMed;
        diag.phi_nl_p90(m) = phiP90;
        diag.phi_nl_mean(m) = phiMean;
        diag.phi_spm_mean(m) = spmMean;
        diag.phi_xpm_mean(m) = xpmMean;
        diag.xpm_to_spm_ratio(m) = xpmMean / max(abs(spmMean), eps);
    end

    if opts.verbose
        print_stats_once_local(mean(Pref, 'omitnan'), phiAcc(:), Tacc(:), 'total', 'vector');
    end

    U = Uout;
    Pout = abs(Uout).^2;
    Eout = sum(Pout, 1);
    diag.mode_pref = Pref;
    diag.mode_input_energy = Ein;
    diag.mode_output_energy = Eout;
    diag.mode_transmission = Eout ./ max(Ein, eps);
    diag.total_transmission = sum(Eout) / max(sum(Ein), eps);
end

function opts = fill_vector_defaults_local(opts, M)
    if ~isfield(opts,'Tmin') || isempty(opts.Tmin), opts.Tmin = 0.10; end
    if ~isfield(opts,'Tmax') || isempty(opts.Tmax), opts.Tmax = 0.95; end
    if ~isfield(opts,'q_percent') || isempty(opts.q_percent), opts.q_percent = 99; end
    if ~isfield(opts,'phi_at_ref') || isempty(opts.phi_at_ref), opts.phi_at_ref = 0.75*pi; end
    if ~isfield(opts,'per_mode') || isempty(opts.per_mode), opts.per_mode = false; end
    if ~isfield(opts,'verbose') || isempty(opts.verbose), opts.verbose = false; end

    if ~isfield(opts,'phi_nl_ref') || isempty(opts.phi_nl_ref), opts.phi_nl_ref = 0.90*pi; end
    if ~isfield(opts,'static_phase_bias') || isempty(opts.static_phase_bias), opts.static_phase_bias = 0.20*pi; end
    if ~isfield(opts,'xpm_weight') || isempty(opts.xpm_weight), opts.xpm_weight = 0.50; end

    if ~isfield(opts,'qwp1_angle') || isempty(opts.qwp1_angle), opts.qwp1_angle = 0.18*pi; end
    if ~isfield(opts,'qwp2_angle') || isempty(opts.qwp2_angle), opts.qwp2_angle = -0.08*pi; end
    if ~isfield(opts,'analyzer_angle') || isempty(opts.analyzer_angle), opts.analyzer_angle = 0.0; end

    if ~isfield(opts,'input_azimuth') || isempty(opts.input_azimuth)
        opts.input_azimuth = 0.08*pi * ones(1, M);
    end
    if ~isfield(opts,'input_ellipticity') || isempty(opts.input_ellipticity)
        opts.input_ellipticity = zeros(1, M);
    end
    if ~isfield(opts,'mode_phase_bias') || isempty(opts.mode_phase_bias)
        opts.mode_phase_bias = linspace(0.04*pi, -0.04*pi, M);
        opts.mode_phase_bias(1) = 0;
    end

    opts.input_azimuth = fit_vector_local(opts.input_azimuth, M, opts.input_azimuth(end));
    opts.input_ellipticity = fit_vector_local(opts.input_ellipticity, M, 0);
    opts.mode_phase_bias = fit_vector_local(opts.mode_phase_bias, M, 0);
end

function angle = get_hwp_angle_local(opts)
    if isfield(opts, 'hwp_angle') && ~isempty(opts.hwp_angle)
        angle = double(opts.hwp_angle);
    else
        angle = double(opts.phi_at_ref);
    end
end

function states = build_input_states_local(opts, M)
    states = zeros(2, M);
    for m = 1:M
        az = opts.input_azimuth(m);
        el = opts.input_ellipticity(m);
        states(:,m) = jones_state_local(az, el);
    end
end

function v = jones_state_local(azimuth, ellipticity)
    R = [cos(azimuth), -sin(azimuth); sin(azimuth), cos(azimuth)];
    base = [cos(ellipticity); 1i * sin(ellipticity)];
    v = R * base;
    nv = norm(v);
    if ~(isfinite(nv) && nv > 0)
        v = [1; 0];
    else
        v = v / nv;
    end
end

function J = waveplate_jones_local(retardance, angle)
    Rm = [cos(angle), -sin(angle); sin(angle), cos(angle)];
    Rp = [cos(angle), sin(angle); -sin(angle), cos(angle)];
    D = diag([exp(0.5i * retardance), exp(-0.5i * retardance)]);
    J = Rp * D * Rm;
end

function p = analyzer_row_local(angle)
    p = [cos(angle), sin(angle)];
end

function Eout = apply_jones_local(Ein, J)
    Eout = Ein * J.';
end

function x = clamp01_local(x)
    x = min(max(x, 0), 1);
end

function v = fit_vector_local(v, N, fillVal)
    v = double(v(:)).';
    if isempty(v)
        v = fillVal * ones(1, N);
        return;
    end
    if numel(v) < N
        v(end+1:N) = fillVal;
    else
        v = v(1:N);
    end
end

function print_stats_once_local(ref, phi, T, tag, modelName)
    persistent printed_keys
    if isempty(printed_keys)
        printed_keys = {};
    end
    key = sprintf('%s_%s', modelName, tag);
    if any(strcmp(printed_keys, key))
        return;
    end
    fprintf('[NPR:%s] %s | ref=%.6e\n', modelName, tag, ref);
    fprintf('[NPR:%s] %s | phi/pi: min=%.4f, median=%.4f, max=%.4f\n', ...
        modelName, tag, min(phi(:))/pi, median(phi(:))/pi, max(phi(:))/pi);
    fprintf('[NPR:%s] %s | T: min=%.4f, median=%.4f, max=%.4f\n', ...
        modelName, tag, min(T(:)), median(T(:)), max(T(:)));
    drawnow;
    printed_keys{end+1} = key; %#ok<AGROW>
end

function [phiMed, phiP90, phiMean] = core_phase_stats_local(phiVec, weightVec)
    phiVec = double(phiVec(:));
    weightVec = double(weightVec(:));

    maskFinite = isfinite(phiVec) & isfinite(weightVec) & (weightVec >= 0);
    phiVec = phiVec(maskFinite);
    weightVec = weightVec(maskFinite);
    if isempty(phiVec)
        phiMed = NaN;
        phiP90 = NaN;
        phiMean = NaN;
        return;
    end

    wmax = max(weightVec);
    if isfinite(wmax) && wmax > 0
        coreMask = (weightVec >= 0.02 * wmax);
        if any(coreMask)
            phiCore = phiVec(coreMask);
            wCore = weightVec(coreMask);
        else
            phiCore = phiVec;
            wCore = weightVec;
        end
    else
        phiCore = phiVec;
        wCore = ones(size(phiVec));
    end

    phiMed = median(phiCore, 'omitnan');
    phiP90 = simple_percentile_local(phiCore, 90);

    wSum = sum(wCore, 'omitnan');
    if ~(isfinite(wSum) && wSum > 0)
        phiMean = mean(phiCore, 'omitnan');
    else
        phiMean = sum(phiCore .* wCore, 'omitnan') / wSum;
    end
end

function p = simple_percentile_local(x, pct)
    x = double(x(:));
    x = x(isfinite(x));
    if isempty(x)
        p = NaN;
        return;
    end
    x = sort(x);
    pct = min(max(double(pct), 0), 100);
    idx = 1 + (numel(x)-1) * (pct/100);
    i0 = floor(idx);
    i1 = ceil(idx);
    if i0 == i1
        p = x(i0);
    else
        t = idx - i0;
        p = (1-t)*x(i0) + t*x(i1);
    end
end

function diag = init_diag_local(M, modelName)
    diag = struct();
    diag.model = char(string(modelName));
    diag.mode_input_energy = nan(1, M);
    diag.mode_output_energy = nan(1, M);
    diag.mode_transmission = nan(1, M);
    diag.mode_pref = nan(1, M);
    diag.phi_nl_median = nan(1, M);
    diag.phi_nl_p90 = nan(1, M);
    diag.phi_nl_mean = nan(1, M);
    diag.phi_spm_mean = nan(1, M);
    diag.phi_xpm_mean = nan(1, M);
    diag.xpm_to_spm_ratio = nan(1, M);
    diag.total_transmission = NaN;
end
