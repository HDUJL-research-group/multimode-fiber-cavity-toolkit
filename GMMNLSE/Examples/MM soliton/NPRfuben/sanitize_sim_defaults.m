function sim0 = sanitize_sim_defaults(sim0, sim, Mused)
%SANITIZE_SIM_DEFAULTS Normalize simulation defaults while preserving user precision.

sim0.midx = 1:Mused;
sim0.gpu_yes = logical(sim.gpu_yes);

if isfield(sim0,'gpuDevice')
    sim0 = rmfield(sim0,'gpuDevice');
end
if isfield(sim0,'step_method')
    sim0 = rmfield(sim0,'step_method');
end

sim0.force_no_adaptive = false;

if ~isfield(sim0,'MPA') || ~isfield(sim0.MPA,'M') || isempty(sim0.MPA.M)
    sim0.MPA.M = 6;
end
sim0.MPA.M = ceil(abs(sim0.MPA.M)/2)*2;

if isfield(sim,'precision') && ~isempty(sim.precision)
    sim0.precision = normalize_precision_local(sim.precision);
elseif ~isfield(sim0,'precision') || isempty(sim0.precision)
    sim0.precision = 'single';
else
    sim0.precision = normalize_precision_local(sim0.precision);
end

if isfield(sim, 'deltaZ') && ~isempty(sim.deltaZ)
    sim0.deltaZ = sim.deltaZ;
else
    sim0.deltaZ = 1e-3;
end

if ~isfield(sim0,'adaptive_deltaZ') || isempty(sim0.adaptive_deltaZ)
    sim0.adaptive_deltaZ = struct();
end
if ~isfield(sim0.adaptive_deltaZ,'threshold') || isempty(sim0.adaptive_deltaZ.threshold)
    sim0.adaptive_deltaZ.threshold = 3e-3;
end
if ~isfield(sim0.adaptive_deltaZ,'min_deltaZ') || isempty(sim0.adaptive_deltaZ.min_deltaZ)
    sim0.adaptive_deltaZ.min_deltaZ = 5e-4;
end
if ~isfield(sim0.adaptive_deltaZ,'max_deltaZ') || isempty(sim0.adaptive_deltaZ.max_deltaZ)
    sim0.adaptive_deltaZ.max_deltaZ = min(sim.save_period/10, 0.05);
end

sim0.center_every = get_or_default_local(sim0, 'center_every', 32);
sim0.window_every = get_or_default_local(sim0, 'window_every', 32);
sim0.use_beat_limit = false;
sim0.debug = get_or_default_local(sim, 'debug', false);
sim0.progress_bar = false;
sim0.propagator_verbose = get_or_default_local(sim, 'propagator_verbose', false);
end

function v = get_or_default_local(S, fieldName, defaultValue)
    if isstruct(S) && isfield(S, fieldName) && ~isempty(S.(fieldName))
        v = S.(fieldName);
    else
        v = defaultValue;
    end
end

function p = normalize_precision_local(p)
    p = lower(char(string(p)));
    if ~ismember(p, {'single','double'})
        p = 'single';
    end
end
