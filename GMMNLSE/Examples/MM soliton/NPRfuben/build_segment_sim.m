function simSeg = build_segment_sim(sim0, segCfg, L0)
%BUILD_SEGMENT_SIM Build per-segment simulation settings.
%
% 关键修复：
%   1) 保留上游 precision / propagator_verbose
%   2) 只覆盖分段步长和段内保存策略

simSeg = sim0;

simSeg.deltaZ = segCfg.deltaZ;
simSeg.adaptive_deltaZ.min_deltaZ = segCfg.adaptive_min_deltaZ;
simSeg.adaptive_deltaZ.max_deltaZ = min(segCfg.adaptive_max_deltaZ, max(L0/5, segCfg.adaptive_min_deltaZ));

if isfield(segCfg, 'precision') && ~isempty(segCfg.precision)
    simSeg.precision = normalize_precision_local(segCfg.precision);
end

simSeg.save_period = L0;

simSeg.progress_bar = false;
if ~isfield(simSeg, 'propagator_verbose') || isempty(simSeg.propagator_verbose)
    simSeg.propagator_verbose = false;
end
if ~isfield(simSeg, 'debug') || isempty(simSeg.debug)
    simSeg.debug = false;
end

if ~isfield(simSeg, 'center_every') || isempty(simSeg.center_every)
    simSeg.center_every = 64;
else
    simSeg.center_every = max(64, round(simSeg.center_every));
end

if ~isfield(simSeg, 'window_every') || isempty(simSeg.window_every)
    simSeg.window_every = 64;
else
    simSeg.window_every = max(64, round(simSeg.window_every));
end
end

function p = normalize_precision_local(p)
    p = lower(char(string(p)));
    if ~ismember(p, {'single','double'})
        p = 'single';
    end
end
