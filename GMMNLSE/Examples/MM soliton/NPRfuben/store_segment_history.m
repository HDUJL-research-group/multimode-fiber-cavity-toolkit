function state = store_segment_history(state, segmentName, propMeta, zOffset_m)
%STORE_SEGMENT_HISTORY Save intra-segment propagation history into state.

    if nargin < 4
        zOffset_m = 0;
    end

    if ~isstruct(propMeta) || ~isfield(propMeta, 'history_fields') || isempty(propMeta.history_fields)
        return;
    end

    key = matlab.lang.makeValidName(char(string(segmentName)));
    if ~isfield(state, 'segment_history') || ~isstruct(state.segment_history) || isempty(state.segment_history)
        state.segment_history = struct();
    end

    H = struct();
    H.segment = char(string(segmentName));
    H.z_local_m = double(local_gather(propMeta.history_z(:)));
    H.z_global_m = zOffset_m + H.z_local_m;
    H.fields = local_gather(propMeta.history_fields);
    if isfield(propMeta, 'history_dt') && ~isempty(propMeta.history_dt)
        H.dt_ps = double(local_gather(propMeta.history_dt));
    elseif isfield(state, 'dt_ps') && ~isempty(state.dt_ps)
        H.dt_ps = double(state.dt_ps);
    else
        H.dt_ps = [];
    end

    state.segment_history.(key) = H;
end

function out = local_gather(x)
    if isa(x, 'gpuArray')
        out = gather(x);
    else
        out = x;
    end
end
