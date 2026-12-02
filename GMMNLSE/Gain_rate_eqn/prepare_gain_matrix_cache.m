function P=prepare_gain_matrix_cache(sim,g,omega,dt,nm)
% Opt-in algebraic cache, rebuilt once per propagation. No N2 state is cached.
% Restricted to scalar multimode MPA, co-pump, wavelength-only cross sections,
% and no native ASE/backward field. Other regimes retain the original solver.
assert(sim.scalar && strcmp(sim.step_method,'MPA') && nm>1);
assert(strcmp(g.pump_direction,'co') && ~g.include_ASE && g.ignore_ASE);
N=numel(omega);cs=g.cross_sections;
assert(numel(cs.absorption)==N && numel(cs.emission)==N ...
    && size(cs.absorption,3)==1 && size(cs.absorption,4)==1 ...
    && size(cs.emission,3)==1 && size(cs.emission,4)==1,'Gain cache requires wavelength-only cross sections.');
P.N=N;P.nm=nm;P.dt=dt;P.f0=sim.f0;P.xy=size(g.N_total);P.xy=P.xy(1:2);
P.O=reshape(g.overlap_factor.signal,prod(P.xy),nm^2);
P.Op=g.overlap_factor.pump(:);P.Ntotal=g.N_total(:);
assert(numel(P.Op)==1 || numel(P.Op)==prod(P.xy));
if numel(P.Op)==1,P.Op=repmat(P.Op,prod(P.xy),1);end
P.active_only=isfield(sim,'gain_matrix_cache_active') && sim.gain_matrix_cache_active;
P.full_cells=prod(P.xy);
if P.active_only
    % Exact zero-ion cells have identically zero N2. No density threshold,
    % transverse interpolation, optical-field crop or modal deletion.
    P.active=find(gather(P.Ntotal)~=0);
    P.O=P.O(P.active,:);P.Op=P.Op(P.active);P.Ntotal=P.Ntotal(P.active);
end
P.active_cells=numel(P.Ntotal);
P.F=reshape(g.FmFnN,nm,nm);P.GammaN=g.GammaN;P.dx2=g.mode_profile_dx^2;
P.abs=reshape(cs.absorption,N,1);P.total=P.abs+reshape(cs.emission,N,1);
photon=(6.62607015e-34/(2*pi)*1e12)*(omega(:)+2*pi*sim.f0);
P.wa=P.abs./photon;P.we=reshape(cs.emission,N,1)./photon;
P.field_scale=sqrt(N*dt*1e-12/g.t_rep);P.inv_tau=1/g.tau;P.eta=1;
if isfield(g,'pump_to_er_transfer_efficiency') && ~isempty(g.pump_to_er_transfer_efficiency)
    P.eta=g.pump_to_er_transfer_efficiency;
end
assert(isnumeric(P.eta) && isscalar(P.eta) && isfinite(P.eta) && P.eta>0 && P.eta<=1);
P.pabs=g.cross_sections_pump.absorption;P.ptotal=P.pabs+g.cross_sections_pump.emission;
% Keep the original solver's two Planck constants; do not silently recalibrate.
P.pa=P.Op.*P.pabs/6.62607004e-34*(g.pump_wavelength*1e-9)/299792458;
P.pe=P.Op.*g.cross_sections_pump.emission/6.62607004e-34*(g.pump_wavelength*1e-9)/299792458;
names={'O','Op','Ntotal','F','GammaN','abs','total','wa','we','pa','pe'};
for k=1:numel(names)
    if sim.gpu_yes,P.(names{k})=gpuArray(P.(names{k}));
    else,P.(names{k})=gather(P.(names{k}));end
end
end
