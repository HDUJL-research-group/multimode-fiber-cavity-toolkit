function [center_ps, packet_center_ps, meta] = modal_pulse_centers_ps(U, dt_ps, gateFrac, lobeFrac)
%MODAL_PULSE_CENTERS_PS Modal pulse centers inside a shared main-pulse packet.
%
% For bound STML states, weak HOMs can remain embedded in the dominant
% packet. A full-window centroid then overweights low-level wings and
% exaggerates walk-off. Here we:
%   1) define a shared packet gate from the total pulse envelope;
%   2) find each mode's dominant lobe inside that packet;
%   3) compute the lobe centroid, not the full-mode centroid.

    if nargin < 3 || isempty(gateFrac)
        gateFrac = 0.50;
    end
    if nargin < 4 || isempty(lobeFrac)
        lobeFrac = 0.50;
    end

    U = gather_if_needed_local(U);
    U = double(U);
    [Nt, M] = size(U);

    center_ps = nan(1, M);
    packet_center_ps = NaN;
    meta = struct('method', 'common-packet main-lobe centroid', ...
                  'gate_idx', [NaN NaN], ...
                  'gate_fraction', gateFrac, ...
                  'lobe_fraction', lobeFrac, ...
                  'mode_gate_fraction', nan(1, M), ...
                  'mode_lobe_fraction', nan(1, M), ...
                  'mode_lobe_idx', nan(M, 2));

    if Nt < 2 || ~(isfinite(dt_ps) && dt_ps > 0)
        return;
    end

    I = abs(U).^2;
    Is = smooth_columns_local(I);
    Itot = sum(Is, 2);

    peakVal = max(Itot);
    if ~(isfinite(peakVal) && peakVal > 0)
        return;
    end

    [~, idx0] = max(Itot);
    thr = max(gateFrac, 1e-4) * peakVal;
    left = idx0;
    right = idx0;

    while left > 1 && Itot(left - 1) >= thr
        left = left - 1;
    end
    while right < Nt && Itot(right + 1) >= thr
        right = right + 1;
    end

    if right <= left
        left = max(1, idx0 - 2);
        right = min(Nt, idx0 + 2);
    end

    t_ps = ((1:Nt).' - (floor(Nt/2) + 1)) * dt_ps;
    gateIdx = left:right;
    meta.gate_idx = [left right];

    Wpkt = Itot(gateIdx);
    denomPkt = sum(Wpkt);
    if isfinite(denomPkt) && denomPkt > 0
        packet_center_ps = sum(t_ps(gateIdx) .* Wpkt) / denomPkt;
    else
        packet_center_ps = t_ps(idx0);
    end

    for m = 1:M
        WmGate = Is(gateIdx, m);
        gateEnergy = sum(WmGate);
        totalEnergy = sum(Is(:, m));
        if isfinite(totalEnergy) && totalEnergy > 0
            meta.mode_gate_fraction(m) = gateEnergy / totalEnergy;
        end

        if ~(isfinite(gateEnergy) && gateEnergy > 0)
            continue;
        end

        [pkVal, pkLocal] = max(WmGate);
        if ~(isfinite(pkVal) && pkVal > 0)
            continue;
        end

        leftLocal = pkLocal;
        rightLocal = pkLocal;
        thrLocal = lobeFrac * pkVal;
        while leftLocal > 1 && WmGate(leftLocal - 1) >= thrLocal
            leftLocal = leftLocal - 1;
        end
        while rightLocal < numel(gateIdx) && WmGate(rightLocal + 1) >= thrLocal
            rightLocal = rightLocal + 1;
        end

        if rightLocal <= leftLocal
            leftLocal = max(1, pkLocal - 1);
            rightLocal = min(numel(gateIdx), pkLocal + 1);
        end

        lobeIdx = gateIdx(leftLocal:rightLocal);
        WmLobe = Is(lobeIdx, m);
        lobeEnergy = sum(WmLobe);
        if isfinite(totalEnergy) && totalEnergy > 0
            meta.mode_lobe_fraction(m) = lobeEnergy / totalEnergy;
        end
        meta.mode_lobe_idx(m, :) = [lobeIdx(1) lobeIdx(end)];

        if ~(isfinite(lobeEnergy) && lobeEnergy > 0)
            continue;
        end

        center_ps(m) = sum(t_ps(lobeIdx) .* WmLobe) / lobeEnergy;
    end
end

function Is = smooth_columns_local(I)
    I = double(I);
    if size(I, 1) < 7
        Is = I;
        return;
    end

    k = [1; 2; 3; 4; 3; 2; 1];
    k = k / sum(k);
    Is = zeros(size(I));
    for m = 1:size(I, 2)
        Is(:, m) = conv(I(:, m), k, 'same');
    end
end

function out = gather_if_needed_local(x)
    if isa(x, 'gpuArray')
        out = gather(x);
    else
        out = x;
    end
end
