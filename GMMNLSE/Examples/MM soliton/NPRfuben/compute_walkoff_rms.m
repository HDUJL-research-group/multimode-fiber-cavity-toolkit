function [walk_rms_fs, ref_mode] = compute_walkoff_rms(center_history_ps, energy_history_arb, Nt, dt_s, policy)
%COMPUTE_WALKOFF_RMS Modal walk-off RMS in fs.
%
% 修复：
%   无有效节点时返回 NaN，而不是 0，避免把“没数据”误判成“完全稳定”。

if isempty(center_history_ps)
    walk_rms_fs = NaN;
    ref_mode = 0;
    return;
end

C = double(center_history_ps);
T = Nt * dt_s;
cfin = C(isfinite(C));
if ~isempty(cfin) && median(abs(cfin)) > 5*T
    C = C * 1e-12;
end

C = unwrap_centers_along_z_local(C, T);

if nargin < 5 || isempty(policy)
    policy = 'packet';
end

switch lower(char(string(policy)))
    case 'packet'
        ref_mode = 0;
        if isempty(energy_history_arb) || ~any(isfinite(energy_history_arb(:)))
            W = double(isfinite(C));
            Cpkt = sum(C .* W, 2, 'omitnan') ./ max(sum(W, 2, 'omitnan'), 1);
        else
            E = double(energy_history_arb);
            E(~isfinite(C)) = NaN;
            Cpkt = sum(C .* E, 2, 'omitnan') ./ sum(E, 2, 'omitnan');
        end
        Dt = C - Cpkt;
    otherwise
        M = size(C,2);
        if strcmpi(policy,'energy') && ~isempty(energy_history_arb)
            Em = energy_history_arb(end,:);
            [~,ref_mode] = max(Em);
        else
            valid_count = sum(isfinite(C),1);
            [~,ref_mode] = max(valid_count);
        end
        Dt = C - C(:,ref_mode);
        Dt(:,ref_mode) = NaN;
end

Dt = Dt(:);
Dt = Dt(isfinite(Dt));

if numel(Dt) < 2
    walk_rms_fs = NaN;
else
    walk_rms_fs = sqrt(mean((Dt*1e15).^2));
end
end

function C_u = unwrap_centers_along_z_local(C_s, T)
if isempty(C_s) || ~isfinite(T) || T <= 0
    C_u = C_s;
    return;
end

C_u = C_s;
halfT = T/2;
[Nz, M] = size(C_u);

for m = 1:M
    for k = 2:Nz
        d = C_u(k,m) - C_u(k-1,m);
        if d > halfT
            C_u(k:end,m) = C_u(k:end,m) - T;
        elseif d < -halfT
            C_u(k:end,m) = C_u(k:end,m) + T;
        end
    end
end
end
