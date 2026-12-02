function [save_z,center_history,energy_history,z_write_idx] = ...
    record_node_inline(save_z,center_history,energy_history,z_write_idx, Znodes, U, dt_ps, varargin)
p = inputParser;
p.addParameter('EnergyScale_J_per_pJ', 1e-12);
p.addParameter('CenterEnergyThresholdpJ', 1e-3);
p.parse(varargin{:});

if z_write_idx >= numel(Znodes)
    return;
end

z_write_idx = z_write_idx + 1;
save_z(z_write_idx) = Znodes(z_write_idx);

E_pJ = per_mode_energy_pJ(U, dt_ps);
energy_history(z_write_idx,1:numel(E_pJ)) = E_pJ;

c_ps = pulse_center_ps(U, dt_ps);
mask = (E_pJ * p.Results.EnergyScale_J_per_pJ) < (p.Results.CenterEnergyThresholdpJ * 1e-12);
c_ps(mask) = NaN;
center_history(z_write_idx,1:numel(c_ps)) = c_ps;
end
