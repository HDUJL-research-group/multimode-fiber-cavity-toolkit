function [A_out, save_z, save_deltaZ, T_delay_out] = SteppingCaller_adaptive( ...
    sim, ...
    G, saturation_parameter, ...
    save_z, save_points, ...
    initial_condition, ...
    prefactor, ...
    D_op, ...
    SK_info, SRa_info, SRb_info, ...
    haw, hbw, ...
    haw_sponRS, hbw_sponRS, sponRS_prefactor)
%STEPPINGCALLER_ADAPTIVE Clean adaptive wrapper.
%
% This wrapper keeps the same public signature as the upstream code, but it
% deliberately uses the same domain convention as SteppingCaller_no_adaptive:
%   - initial_condition.fields is time-domain
%   - the low-level stepping_*_adaptive routines operate in frequency-domain
%     and therefore receive ifft(time_domain_field)
%   - saved A_out slices are time-domain fft(frequency_domain_field)
%
% The previous local copy had accumulated duplicated retry/watchdog logic and
% inconsistent fft/ifft directions, which showed up as 1/N energy loss and
% z=0 retry loops in the passive GRIN segment.

    verbose = isfield(sim, 'propagator_verbose') && logical(sim.propagator_verbose);

    if ndims(initial_condition.fields) == 3
        U0 = initial_condition.fields(:,:,end);
    else
        U0 = initial_condition.fields;
    end

    if isempty(U0)
        error('SteppingCaller_adaptive:MissingInputField', ...
            'initial_condition.fields is empty.');
    end

    if ~isfield(initial_condition, 'dt') || isempty(initial_condition.dt)
        error('SteppingCaller_adaptive:MissingDt', ...
            'initial_condition.dt is missing.');
    end

    dt = double(initial_condition.dt);
    if ~isfinite(dt) || dt <= 0
        error('SteppingCaller_adaptive:BadDt', ...
            'initial_condition.dt must be positive and finite.');
    end

    if isfield(initial_condition, 'fields_cpu') && ~isempty(initial_condition.fields_cpu)
        src = initial_condition.fields_cpu;
        if isa(U0, 'gpuArray') && ~isa(src, 'gpuArray')
            src = gpuArray(src);
        elseif ~isa(U0, 'gpuArray') && isa(src, 'gpuArray')
            src = gather(src);
        end
        U0 = cast(src, 'like', U0);
    end

    U0 = complex(U0);
    [Nt, num_modes] = size(U0);
    n_saves = numel(save_z);

    A_out = zeros(Nt, num_modes, n_saves, 'like', U0);
    A_out(:,:,1) = U0;
    save_deltaZ = zeros(n_saves, 1, 'like', save_z);
    T_delay_out = zeros(n_saves, 1, 'like', save_z);

    A = ifft(U0, [], 1);  % time -> frequency, consistent with no-adaptive path
    a5 = [];
    z = 0;
    save_i = 2;
    step_k = 0;
    last_step = 0;

    min_deltaZ = local_get_step_limit(sim, 'min_deltaZ', 5e-6);
    max_deltaZ = local_get_step_limit(sim, 'max_deltaZ', max(save_z(end), min_deltaZ));
    deltaZ = local_clamp_step(local_get_initial_deltaZ(sim, min_deltaZ), min_deltaZ, max_deltaZ);

    if ~isfield(sim, 'pulse_centering') || isempty(sim.pulse_centering)
        sim.pulse_centering = false;
    end
    center_every = local_get_positive_int(sim, 'center_every', 8);
    window_every = local_get_positive_int(sim, 'window_every', 8);
    has_window = isfield(sim, 'damped_freq_window') && ~isempty(sim.damped_freq_window);
    heartbeat_every = local_get_positive_int(sim, 'heartbeat_every', 500);
    heartbeat_tic = tic;

    if ~isfield(sim, 'gain_model') || isempty(sim.gain_model)
        sim.gain_model = 0;
    end
    gain_str = local_gain_suffix(sim);
    if isfield(sim, 'step_method') && ~isempty(sim.step_method)
        stepping_func = str2func(['stepping_' char(sim.step_method) '_' gain_str '_adaptive']);
    else
        stepping_func = @stepping_MPA_nogain_adaptive;
    end

    if verbose
        fprintf('[SC] enter clean adaptive loop | z_end=%.6g | deltaZ=%.3g | min=%.3g | max=%.3g | step=%s\n', ...
            double(save_z(end)), double(deltaZ), double(min_deltaZ), double(max_deltaZ), func2str(stepping_func));
        drawnow('limitrate');
    end

    while z + eps(z) < save_z(end)
        next_save_z = save_z(min(save_i, n_saves));
        remaining = max(0, next_save_z - z);
        if remaining <= 0
            local_save_current();
            continue;
        end

        step_use = local_prepare_step(deltaZ, remaining, min_deltaZ, max_deltaZ);
        sim_step = sim;
        sim_step.deltaZ = step_use;
        if ~isfield(sim_step, 'adaptive_deltaZ') || ~isstruct(sim_step.adaptive_deltaZ)
            sim_step.adaptive_deltaZ = struct();
        end
        sim_step.adaptive_deltaZ.min_deltaZ = min_deltaZ;
        sim_step.adaptive_deltaZ.max_deltaZ = max_deltaZ;

        accepted = false;
        retry_count = 0;
        fail_reason = '';
        fail_detail = '';

        while ~accepted
            step_use = local_prepare_step(step_use, remaining, min_deltaZ, max_deltaZ);
            sim_step.deltaZ = step_use;

            try
                [A_try, a5_try, opt_deltaZ, ok] = stepping_func( ...
                    A, dt, ...
                    sim_step, prefactor, ...
                    SRa_info, SRb_info, SK_info, ...
                    D_op, ...
                    haw, hbw, ...
                    haw_sponRS, hbw_sponRS, sponRS_prefactor, ...
                    a5, ...
                    G, saturation_parameter);

                if ~ok
                    fail_reason = sprintf('stepper rejected step (opt_deltaZ=%.3g)', double(local_value_or_nan(opt_deltaZ)));
                elseif ~local_valid_field(A_try)
                    fail_reason = 'bad field returned';
                else
                    accepted = true;
                    A = A_try;
                    a5 = a5_try;
                    next_deltaZ = local_next_step(opt_deltaZ, step_use, min_deltaZ, max_deltaZ);
                end
            catch ME
                fail_reason = ME.message;
                fail_detail = getReport(ME,'extended','hyperlinks','off');
            end

            if accepted
                break;
            end

            retry_count = retry_count + 1;
            if retry_count >= 12
                error('SteppingCaller_adaptive:PersistentBadField', ...
                    ['Persistent bad field at z=%g after %d retries ' ...
                     '(deltaZ=%g). Last reason: %s\nUnderlying report:\n%s'], ...
                    z, retry_count, step_use, fail_reason,fail_detail);
            end

            step_use = local_retry_step(step_use, min_deltaZ, max_deltaZ);
            if verbose
                fprintf('[SC] retry @ z=%.6g | deltaZ=%.3g | reason=%s\n', ...
                    double(z), double(step_use), fail_reason);
                drawnow('limitrate');
            end
        end

        last_step = step_use;
        z = z + step_use;
        step_k = step_k + 1;

        if has_window && mod(step_k, window_every) == 0
            A = local_apply_window(A, sim.damped_freq_window);
        end

        T_delay = 0;
        if sim.pulse_centering && mod(step_k, center_every) == 0
            [A, T_delay] = local_center_pulse(A, dt);
        end

        deltaZ = next_deltaZ;

        if save_i <= n_saves && z + eps(z) >= save_z(save_i)
            local_save_current(T_delay);
        end

        if verbose && (mod(step_k, heartbeat_every) == 0 || toc(heartbeat_tic) > 1.0)
            fprintf('[SC] z=%.6g/%.6g | deltaZ=%.3g | step=%d\n', ...
                double(z), double(save_z(end)), double(deltaZ), step_k);
            drawnow('limitrate');
            heartbeat_tic = tic;
        end
    end

    while save_i <= n_saves
        local_save_current(0);
    end

    function local_save_current(varargin)
        td = 0;
        if nargin >= 1 && ~isempty(varargin{1})
            td = varargin{1};
        end
        if save_i > n_saves
            return;
        end
        A_out(:,:,save_i) = fft(A, [], 1);
        save_deltaZ(save_i) = last_step;
        T_delay_out(save_i) = td;
        save_i = save_i + 1;
    end
end

function gain_str = local_gain_suffix(sim)
    switch int32(sim.gain_model)
        case 2
            if isfield(sim, 'midx') && numel(sim.midx) == 1
                gain_str = 'SMGaussianGain';
            else
                gain_str = 'MMGaussianGain';
            end
        otherwise
            gain_str = 'nogain';
    end
end

function tf = local_valid_field(A)
    tf = ~isempty(A) && isnumeric(A) && all(isfinite(A(:))) && any(abs(A(:)) > 0);
end

function v = local_get_step_limit(sim, field_name, default_value)
    v = default_value;
    if isfield(sim, 'adaptive_deltaZ') && isstruct(sim.adaptive_deltaZ) && ...
            isfield(sim.adaptive_deltaZ, field_name) && ~isempty(sim.adaptive_deltaZ.(field_name))
        v = double(sim.adaptive_deltaZ.(field_name));
    end
    if ~isfinite(v) || v <= 0
        v = default_value;
    end
end

function v = local_get_initial_deltaZ(sim, default_value)
    v = default_value;
    if isfield(sim, 'deltaZ') && ~isempty(sim.deltaZ)
        v = double(sim.deltaZ);
    end
    if ~isfinite(v) || v <= 0
        v = default_value;
    end
end

function v = local_get_positive_int(sim, field_name, default_value)
    v = default_value;
    if isfield(sim, field_name) && ~isempty(sim.(field_name))
        v = round(double(sim.(field_name)));
    end
    if ~isfinite(v) || v < 1
        v = default_value;
    end
end

function step = local_prepare_step(step, remaining, min_deltaZ, max_deltaZ)
    step = double(step);
    remaining = double(remaining);
    if ~isfinite(step) || step <= 0
        step = min_deltaZ;
    end
    if remaining <= min_deltaZ
        step = remaining;
    else
        step = min(step, remaining);
        step = local_clamp_step(step, min_deltaZ, max_deltaZ);
    end
end

function step = local_clamp_step(step, min_deltaZ, max_deltaZ)
    step = max(min_deltaZ, min(max_deltaZ, step));
end

function step = local_retry_step(step, min_deltaZ, max_deltaZ)
    step = max(min_deltaZ, 0.5 * double(step));
    step = local_clamp_step(step, min_deltaZ, max_deltaZ);
end

function step = local_next_step(opt_deltaZ, step_used, min_deltaZ, max_deltaZ)
    step = local_value_or_nan(opt_deltaZ);
    if ~isfinite(step) || step <= 0
        step = step_used;
    end
    if abs(step - step_used) < 1e-12 * max(1, abs(step_used))
        step = step_used;
    end
    step = local_clamp_step(step, min_deltaZ, max_deltaZ);
end

function v = local_value_or_nan(v)
    if isempty(v)
        v = NaN;
    end
    if isa(v, 'gpuArray')
        v = gather(v);
    end
    v = double(v(1));
end

function A = local_apply_window(A, W)
    U = fft(A, [], 1);
    E0 = sum(abs(U).^2, 1);
    W = cast(W, 'like', U);
    if isvector(W)
        W = reshape(W, [], 1);
    end
    U = U .* W;
    E1 = sum(abs(U).^2, 1);
    scale = sqrt(max(E0, eps) ./ max(E1, eps));
    U = U .* reshape(scale, 1, []);
    A = ifft(U, [], 1);
end

function [A, T_delay] = local_center_pulse(A, dt)
    U = fft(A, [], 1);
    Nt = size(U, 1);
    Itotal = sum(abs(U).^2, 2);
    [~, kmax] = max(Itotal);
    shift = kmax - 1 - floor(Nt/2);
    if shift ~= 0
        U = circshift(U, -shift, 1);
        A = ifft(U, [], 1);
    end
    T_delay = double(shift) * double(dt);
end
