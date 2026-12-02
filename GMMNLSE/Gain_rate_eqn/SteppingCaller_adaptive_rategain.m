function [A_out, Power, save_z, save_deltaZ, T_delay_out, N2] = SteppingCaller_adaptive_rategain( ...
    sim, gain_rate_eqn, ...
    save_z, save_points, ...
    initial_condition, ...
    prefactor, ...
    omegas, D_op, ...
    SK_info, SRa_info, SRb_info, ...
    haw, hbw, ...
    haw_sponRS, hbw_sponRS, sponRS_prefactor)
%STEPPINGCALLER_ADAPTIVE_RATEGAIN Frozen-gain compatibility path.
%
% This is a pragmatic paper-workflow replacement for the full rate-equation
% solver. It maps the pump setting to an effective Gaussian gain coefficient
% and, importantly, uses a finite multimode saturation intensity so the gain
% clamps once the cavity pulse builds up.

    if nargin < 16
        error('SteppingCaller_adaptive_rategain:NotEnoughInputs', ...
            'Not enough input arguments.');
    end

    sim_safe = sim;
    sim_safe.gain_model = 2;
    sim_safe.precision = 'double';

    if ~isfield(sim_safe, 'progress_bar') || isempty(sim_safe.progress_bar)
        sim_safe.progress_bar = false;
    end
    if ~isfield(sim_safe, 'debug') || isempty(sim_safe.debug)
        sim_safe.debug = false;
    end
    if ~isfield(sim_safe, 'propagator_verbose') || isempty(sim_safe.propagator_verbose)
        sim_safe.propagator_verbose = false;
    end

    initial_condition = local_rebuild_initial_condition(initial_condition, sim_safe);
    Nt = size(initial_condition.fields, 1);

    [G, saturation_parameter, inversion_like] = local_build_flat_frozen_gain( ...
        sim_safe, gain_rate_eqn, initial_condition.fields, Nt);

    [A_out, save_z, save_deltaZ, T_delay_out] = SteppingCaller_adaptive( ...
        sim_safe, ...
        G, saturation_parameter, ...
        save_z, save_points, ...
        initial_condition, ...
        prefactor, ...
        D_op, ...
        SK_info, SRa_info, SRb_info, ...
        haw, hbw, ...
        haw_sponRS, hbw_sponRS, sponRS_prefactor);

    Power = local_compute_energy_trace(A_out, initial_condition.dt);

    if isfield(gain_rate_eqn, 'export_N2') && logical(gain_rate_eqn.export_N2)
        N2 = repmat(double(inversion_like), numel(save_z), 1);
    else
        N2 = [];
    end

    %#ok<NASGU>
    omegas = [];
end

function initial_condition = local_rebuild_initial_condition(initial_condition, sim)
    if isfield(initial_condition, 'fields_cpu') && ~isempty(initial_condition.fields_cpu)
        src = complex(double(initial_condition.fields_cpu));
    else
        if ~isfield(initial_condition, 'fields') || isempty(initial_condition.fields)
            error('SteppingCaller_adaptive_rategain:MissingFields', ...
                'initial_condition.fields and fields_cpu are both missing.');
        end

        src = initial_condition.fields;
        if isa(src, 'gpuArray')
            src = gather(src);
        end
        src = complex(double(src));
    end

    initial_condition.fields_cpu = src;

    if isfield(sim, 'gpu_yes') && sim.gpu_yes
        initial_condition.fields = gpuArray(src);
    else
        initial_condition.fields = src;
    end

    if isfield(initial_condition, 'dt') && ~isempty(initial_condition.dt)
        initial_condition.dt = double(initial_condition.dt);
    end
end

function [G, saturation_parameter, inversion_like] = local_build_flat_frozen_gain(sim, gain_rate_eqn, field0, Nt)
    if isa(field0, 'gpuArray')
        toLike = @(x) gpuArray(double(x));
    else
        toLike = @(x) double(x);
    end

    Ppump_W = 0;
    if isfield(gain_rate_eqn, 'copump_power') && ~isempty(gain_rate_eqn.copump_power)
        Ppump_W = Ppump_W + double(gain_rate_eqn.copump_power);
    end
    if isfield(gain_rate_eqn, 'counterpump_power') && ~isempty(gain_rate_eqn.counterpump_power)
        Ppump_W = Ppump_W + double(gain_rate_eqn.counterpump_power);
    end

    inversion_like = 0.35 + 0.55 * (Ppump_W / (Ppump_W + 0.8));
    inversion_like = min(max(inversion_like, 0.35), 0.90);

    g0_per_m = 0.55 + 0.85 * ((inversion_like - 0.35) / (0.90 - 0.35));
    g0_per_m = min(max(g0_per_m, 0.55), 1.40);
    if isfield(sim, 'frozen_gain_g0_per_m') && ~isempty(sim.frozen_gain_g0_per_m)
        g0_per_m = double(sim.frozen_gain_g0_per_m);
    end

    sat_intensity = 26; % J/m^2, consistent with MM Gaussian-gain examples
    if isfield(sim, 'frozen_gain_sat_intensity') && ~isempty(sim.frozen_gain_sat_intensity)
        sat_intensity = double(sim.frozen_gain_sat_intensity);
    end
    sat_intensity = min(max(sat_intensity, 5), 200);

    G = toLike(g0_per_m * ones(Nt, 1));
    saturation_parameter = toLike(sat_intensity);
end

function eTrace = local_compute_energy_trace(A_out, dt)
    if isempty(A_out)
        eTrace = [];
        return;
    end

    if isa(dt, 'gpuArray')
        dt = gather(dt);
    end
    dt = double(dt);
    if isempty(dt) || ~isfinite(dt)
        dt = 1;
    end

    X = A_out;
    if isa(X, 'gpuArray')
        X = gather(X);
    end

    X = abs(X).^2;
    nd = ndims(X);

    if nd == 3
        eTrace = squeeze(sum(sum(X, 1), 2)) * dt;
    elseif nd == 2
        eTrace = sum(sum(X, 1), 2) * dt;
    else
        eTrace = sum(X(:)) * dt;
    end

    eTrace = reshape(double(eTrace), [], 1);
end
