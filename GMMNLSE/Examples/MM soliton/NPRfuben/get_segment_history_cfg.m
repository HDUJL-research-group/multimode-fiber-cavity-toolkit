function cfg = get_segment_history_cfg(project, segmentName, L0)
%GET_SEGMENT_HISTORY_CFG Read per-segment diagnostic history settings.

    cfg = struct('enabled', false, 'save_period_m', L0);

    if ~(isfield(project, 'runtime') && isstruct(project.runtime) && ...
            isfield(project.runtime, 'segment_history') && isstruct(project.runtime.segment_history))
        return;
    end

    sh = project.runtime.segment_history;
    if ~isfield(sh, 'enabled') || ~logical(sh.enabled)
        return;
    end

    cfg.enabled = true;

    if isfield(sh, 'save_period_m') && ~isempty(sh.save_period_m) && isfinite(sh.save_period_m) && sh.save_period_m > 0
        cfg.save_period_m = min(double(sh.save_period_m), double(L0));
    end

    key = lower(regexprep(char(string(segmentName)), '[^a-z0-9]', ''));
    if isfield(sh, [key '_save_period_m'])
        val = sh.([key '_save_period_m']);
        if ~isempty(val) && isfinite(val) && val > 0
            cfg.save_period_m = min(double(val), double(L0));
        end
    end
end
