function out = modal_effective_walkoff_ps(U, dt_ps, varargin)
%MODAL_EFFECTIVE_WALKOFF_PS Energy-weighted modal walk-off in one pulse packet.
%
% This diagnostic is designed for weak-HOM STML states.  Instead of using
% mode 1 as the only reference, it first finds the shared pulse packet from
% the total intensity envelope and then reports modal delays relative to the
% energy-weighted packet center.  This avoids interpreting weak modal wings as
% a large physical separation of the energy-carrying pulse packet.

    p = inputParser;
    p.addParameter('GateFrac', 0.20, @(x) isnumeric(x) && isscalar(x) && x > 0 && x < 1);
    p.addParameter('LobeFrac', 0.50, @(x) isnumeric(x) && isscalar(x) && x > 0 && x < 1);
    p.addParameter('MinEnergyFraction', 1e-3, @(x) isnumeric(x) && isscalar(x) && x >= 0);
    p.parse(varargin{:});
    opt = p.Results;

    U = gather_if_needed_local(U);
    U = double(U);
    if isempty(U) || size(U, 1) < 2 || ~(isfinite(dt_ps) && dt_ps > 0)
        out = empty_out_local();
        return;
    end

    [center_ps, packet_center_ps, meta] = modal_pulse_centers_ps( ...
        U, dt_ps, opt.GateFrac, opt.LobeFrac);

    energy_pJ = sum(abs(U).^2, 1) * dt_ps;
    energy_pJ = double(energy_pJ(:)).';
    Etot = sum(energy_pJ, 'omitnan');
    if ~(isfinite(Etot) && Etot > 0)
        out = empty_out_local();
        out.center_ps = center_ps;
        out.packet_center_ps = packet_center_ps;
        out.energy_pJ = energy_pJ;
        out.meta = meta;
        return;
    end

    energy_frac = energy_pJ / Etot;
    valid = isfinite(center_ps) & isfinite(energy_frac) & energy_frac >= opt.MinEnergyFraction;

    delay_ps = center_ps - packet_center_ps;
    weighted_rms_ps = NaN;
    spread_ps = NaN;
    packet_energy_center_ps = NaN;

    if nnz(valid) >= 1
        w = energy_frac(valid);
        w = w / max(sum(w), eps);
        cValid = center_ps(valid);
        packet_energy_center_ps = sum(w .* cValid);
        dValid = cValid - packet_energy_center_ps;
        weighted_rms_ps = sqrt(sum(w .* dValid.^2));
        if nnz(valid) >= 2
            spread_ps = max(cValid) - min(cValid);
        else
            spread_ps = 0;
        end
        delay_ps(valid) = dValid;
    end

    out = struct();
    out.method = 'shared-packet energy-weighted lobe centroid';
    out.center_ps = center_ps;
    out.packet_center_ps = packet_center_ps;
    out.packet_energy_center_ps = packet_energy_center_ps;
    out.delay_ps = delay_ps;
    out.energy_pJ = energy_pJ;
    out.energy_frac = energy_frac;
    out.valid_modes = valid;
    out.weighted_rms_ps = weighted_rms_ps;
    out.spread_ps = spread_ps;
    out.meta = meta;
end

function out = empty_out_local()
    out = struct( ...
        'method', 'shared-packet energy-weighted lobe centroid', ...
        'center_ps', [], ...
        'packet_center_ps', NaN, ...
        'packet_energy_center_ps', NaN, ...
        'delay_ps', [], ...
        'energy_pJ', [], ...
        'energy_frac', [], ...
        'valid_modes', [], ...
        'weighted_rms_ps', NaN, ...
        'spread_ps', NaN, ...
        'meta', struct());
end

function out = gather_if_needed_local(x)
    if isa(x, 'gpuArray')
        out = gather(x);
    else
        out = x;
    end
end
