function [stop, flags] = convergence_check(rt, EportLog, FracLog, FixRes, Dspec, WalkRMS, cfg)
%CONVERGENCE_CHECK Practical convergence gate for lock-search.
%
% 当前约定：
%   FixRes 必须是“时间+相位对齐后的残差”

flags = struct('E',false,'F',false,'Fix',false,'Spec',false,'Walk',true);
stop  = false;

if rt <= cfg.win
    return;
end

Ewin = EportLog(rt-cfg.win+1:rt);
if all(isfinite(Ewin))
    denom = max(abs(mean(Ewin)), eps);
    flags.E = (max(Ewin)-min(Ewin)) / denom < cfg.tolEnergy;
end

fNow = FracLog(rt,:);
fPrev = FracLog(rt-1,:);
if all(isfinite(fNow)) && all(isfinite(fPrev))
    flags.F = max(abs(fNow - fPrev)) < cfg.tolFrac;
end

if isfield(cfg,'requireFix') && cfg.requireFix
    flags.Fix = isfinite(FixRes(rt)) && FixRes(rt) < cfg.tolFix;
else
    flags.Fix = true;
end

if isfield(cfg,'requireSpec') && cfg.requireSpec
    flags.Spec = isfinite(Dspec(rt)) && Dspec(rt) < cfg.tolSpec;
else
    flags.Spec = true;
end

if isfield(cfg,'requireWalk') && cfg.requireWalk
    Wwin = WalkRMS(rt-cfg.win+1:rt);
    flags.Walk = isfinite(WalkRMS(rt)) && (WalkRMS(rt) < cfg.tolWalk_fs);
    if flags.Walk && all(isfinite(Wwin))
        flags.Walk = flags.Walk && ...
            ((max(Wwin)-min(Wwin))/max(abs(mean(Wwin)), eps) < cfg.tolWalk_delta);
    end
else
    flags.Walk = true;
end

stop = flags.E && flags.F && flags.Fix && flags.Spec && flags.Walk;
end
