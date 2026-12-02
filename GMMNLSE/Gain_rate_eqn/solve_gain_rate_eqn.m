function varargout = solve_gain_rate_eqn(direction,...
                                         sim,gain_rate_eqn,...
                                         signal_fields,signal_fields_backward,Power_pump_forward,Power_pump_backward,Power_ASE_forward,Power_ASE_backward,...
                                         omegas,dt,...
                                         first_backward_before_iterations)
%SOLVE_GAIN_RATE_EQN Solves the power of pump, ASE, and signal at
%z+-deltaZ, where +- depends on the propagation direction, forward or
%backward.
% It first solves N2, the ion density of the upper state, and uses this
% to calculate the power.
%
% computational dimension: (Nx,Nx,num_modes,num_modes,N,M,num_polarization), M: parallelization in MPA

if isfield(sim,'gain_matrix_cache') && sim.gain_matrix_cache ...
        && isfield(gain_rate_eqn,'gain_matrix_cache_data') ...
        && strcmp(direction,'forward') && ~first_backward_before_iterations ...
        && isscalar(signal_fields_backward) && isequal(gather(signal_fields_backward),0)
    P=gain_rate_eqn.gain_matrix_cache_data;
    assert(P.N==numel(omegas) && P.dt==dt && P.f0==sim.f0,'Stale gain matrix cache.');
    [pp,G,N2]=solve_gain_matrix_cached(signal_fields,Power_pump_forward,sim.small_deltaZ,P);
    varargout={pp,Power_ASE_forward,G,N2};return;
end

N = length(omegas); % the number of time/frequency points
time_window = N*(dt*1e-12); % unit: s
df = 1/(N*dt); % unit: THz
hbar = 6.62607015e-34/(2*pi);
E_photon = (hbar*1e12)*permute(omegas + 2*pi*sim.f0, [2 3 4 5 1]); % size: (1,1,1,1,N), unit: J

M = size(signal_fields,3); % the number of parallelization in the MPA-stepping method

if sim.scalar
    num_spatial_modes = size(signal_fields,2);
else % polarized fields
    num_spatial_modes = size(signal_fields,2)/2;
end

E_forward  = signal_fields         *sqrt(time_window/gain_rate_eqn.t_rep);
E_backward = signal_fields_backward*sqrt(time_window/gain_rate_eqn.t_rep); % change it to the correct physical unit of W
                                                                   % AmAn*time_window = pulse energy
                                                                   % pulse energy/t_rep = W
                                                                   % t_rep: the time for a pulse to finish one round trip
Pdf_ASE_forward  = Power_ASE_forward *df; % W
Pdf_ASE_backward = Power_ASE_backward*df; % W

% AmAn field tensor
diag_idx = shiftdim(permute(0:num_spatial_modes^2*N:(num_spatial_modes^2*N*(M-1)),[1 3 4 2]) + permute(0:num_spatial_modes^2:(num_spatial_modes^2*(N-1)),[1 3 2]) + (1:(num_spatial_modes+1):num_spatial_modes^2)',-2); % find out the indices of the diagonal elements
if ~first_backward_before_iterations
    if sim.scalar
        % Calculate AmAn and change it to the correct unit of W
        AmAn_forward  = permute(E_forward ,[4 5 2 6 1 3]).*permute(conj(E_forward ),[4 5 6 2 1 3]); % size: (1,1,num_modes,num_modes,N,M)
        AmAn_backward = permute(E_backward,[4 5 2 6 1 3]).*permute(conj(E_backward),[4 5 6 2 1 3]); % size: (1,1,num_modes,num_modes,N,M)
    else
        % Calculate AmAn and change it to the correct unit of W
        polarized_E_forward  = cat(4,E_forward(:,1:2:end-1,:),E_forward(:,2:2:end,:)); % separate the polarization modes
        AmAn_forward_p1  = permute(polarized_E_forward(:,:,:,1),[4 5 2 6 1 3]).*permute(conj(polarized_E_forward(:,:,:,1)),[4 5 6 2 1 3]);
        AmAn_forward_p2  = permute(polarized_E_forward(:,:,:,2),[4 5 2 6 1 3]).*permute(conj(polarized_E_forward(:,:,:,2)),[4 5 6 2 1 3]);
        AmAn_forward  = AmAn_forward_p1 + AmAn_forward_p2; % size: (1,1,num_modes,num_modes,N,M)
        polarized_E_backward = cat(4,E_backward(:,1:2:end-1,:),E_backward(:,2:2:end,:)); % separate the polarization modes
        AmAn_backward_p1 = permute(polarized_E_backward(:,:,:,1),[4 5 2 6 1 3]).*permute(conj(polarized_E_backward(:,:,:,1)),[4 5 6 2 1 3]);
        AmAn_backward_p2 = permute(polarized_E_backward(:,:,:,2),[4 5 2 6 1 3]).*permute(conj(polarized_E_backward(:,:,:,2)),[4 5 6 2 1 3]);
        AmAn_backward = AmAn_backward_p1 + AmAn_backward_p2; % size: (1,1,num_modes,num_modes,N,M)
        
        clear AmAn_forward_p1 AmAn_forward_p2 AmAn_backward_p1 AmAn_backward_p2;
    end
    if numel(signal_fields_backward) == 1
        AmAn = AmAn_forward; % No backward fields
    else
        AmAn = AmAn_forward + AmAn_backward;
    end
    clear AmAn_forward AmAn_backward
else
    if sim.gpu_yes
        AmAn = zeros(1,1,num_spatial_modes,num_spatial_modes,N,M,'gpuArray');
    else
        AmAn = zeros(1,1,num_spatial_modes,num_spatial_modes,N,M);
    end
end


% -------------------------------------------------------------------------
% --------------------- Rate equation to get N2 ---------------------------
% -------------------------------------------------------------------------

% Ion density in the upper state
N2 = solve_N2( sim,gain_rate_eqn,gain_rate_eqn.N_total,E_photon,diag_idx,gain_rate_eqn.overlap_factor,gain_rate_eqn.cross_sections_pump,gain_rate_eqn.cross_sections,Power_pump_forward,Power_pump_backward,Pdf_ASE_forward,Pdf_ASE_backward,AmAn,first_backward_before_iterations ); % unit: 1/um^3

% -------------------------------------------------------------------------
% -------------- Power equation to get Power_next_step --------------------
% -------------------------------------------------------------------------
if isequal(sim.step_method,'RK4IP') % single mode
    dx = [];
    A_core = pi*(gain_rate_eqn.core_diameter/2)^2;
    deltaZ = sim.deltaZ; % the step size in RK4IP
else % use MPA for multimode
    dx = gain_rate_eqn.mode_profile_dx; % unit: um
    A_core = [];
    switch direction
        case 'forward'
            deltaZ = sim.small_deltaZ; % the small step size in MPA
        case 'backward'
            % During 'backward' propagation, only pump and ASE powers are updated,
            % which don't require MPA.
            deltaZ = sim.deltaZ; % the large step size in MPA
    end
end

% Power
switch direction
    case 'forward'
        % at z+deltaZ
        Power_pump_forward     = solve_Power( 'pump',  sim.scalar,deltaZ*1e6,dx,A_core,num_spatial_modes,gain_rate_eqn.sponASE_spatial_modes,gain_rate_eqn.overlap_factor.pump,  gain_rate_eqn.cross_sections_pump,N2,gain_rate_eqn.N_total,Power_pump_forward,        [], gain_rate_eqn.GammaN,    [],          []); % no spontaneous term for pump
        if gain_rate_eqn.include_ASE
            Power_ASE_forward  = solve_Power( 'ASE',   sim.scalar,deltaZ*1e6,dx,A_core,num_spatial_modes,gain_rate_eqn.sponASE_spatial_modes,gain_rate_eqn.overlap_factor.signal,gain_rate_eqn.cross_sections,     N2,gain_rate_eqn.N_total,Power_ASE_forward,   E_photon,     [], gain_rate_eqn.FmFnN,          []);
        end
        
        if isequal(sim.step_method,'RK4IP') % Rk4IP treats the gain as dispersion, so there is no need to compute g*Am
            field_input = [];
        else % multimode
            if sim.scalar
                field_input = permute(signal_fields,[4 5 2 6 1 3]);
            else % polarized fields
                polarized_fields = cat(4,signal_fields(:,1:2:end-1,:),signal_fields(:,2:2:end,:)); % separate the polarization modes
                field_input = permute(polarized_fields,[5 6 2 7 1 3 4]);
            end
        end
        [~,G]                  = solve_Power( 'signal',sim.scalar,deltaZ*1e6,dx,A_core,num_spatial_modes,gain_rate_eqn.sponASE_spatial_modes,gain_rate_eqn.overlap_factor.signal,gain_rate_eqn.cross_sections,     N2,gain_rate_eqn.N_total,                 [],       [],     [], gain_rate_eqn.FmFnN, field_input); % no spontaneous term for signal
    case 'backward'
        % at z-deltaZ
        Power_pump_backward    = solve_Power( 'pump',  sim.scalar,deltaZ*1e6,dx,A_core,num_spatial_modes,gain_rate_eqn.sponASE_spatial_modes,gain_rate_eqn.overlap_factor.pump,  gain_rate_eqn.cross_sections_pump,N2,gain_rate_eqn.N_total,Power_pump_backward,       [], gain_rate_eqn.GammaN,    [],          []); % no spontaneous term for pump
        if gain_rate_eqn.include_ASE
            Power_ASE_backward = solve_Power( 'ASE',   sim.scalar,deltaZ*1e6,dx,A_core,num_spatial_modes,gain_rate_eqn.sponASE_spatial_modes,gain_rate_eqn.overlap_factor.signal,gain_rate_eqn.cross_sections,     N2,gain_rate_eqn.N_total,Power_ASE_backward,  E_photon,     [], gain_rate_eqn.FmFnN,          []);
        end
end

% Change the size back to (N,num_modes)
if isequal(direction,'forward')
    if sim.scalar || isequal(sim.step_method,'RK4IP')
        G = permute(G,[5 3 6 1 2 4]);
    else % polarized fields
        % "recovery_idx" is used to put the separated polarization modes
        % back into the same dimension of array.
        recovery_idx = [(1:num_spatial_modes);(1:num_spatial_modes)+num_spatial_modes];
        recovery_idx = recovery_idx(:);
        G = cat(3,G(:,:,:,:,:,:,1),G(:,:,:,:,:,:,2));
        G = permute(G(:,:,recovery_idx,:,:,:),[5 3 6 1 2 4]);
    end
end

switch direction
    case 'forward'
        varargout = {Power_pump_forward, Power_ASE_forward, G,N2};
    case 'backward'
        varargout = {Power_pump_backward,Power_ASE_backward,  N2};
end

end

function N2 = solve_N2( sim,gain_rate_eqn,N_total,E_photon,diag_idx,overlap_factor,cross_sections_pump,cross_sections,Power_pump_forward,Power_pump_backward,Power_ASE_forward,Power_ASE_backward,AmAn,first_backward_before_iterations )
%SOLVE_N2 solves the ion density in the upper state under the steady state of the
%rate equation
%
% computational dimension here: (Nx,Nx,num_modes,num_modes,N,M), M: parallelization in MPA

h = 6.62607004e-34;
c = 299792458;

% Rate/photon_energy:
% size: (Nx^2,num_modes,N), unit: W
% pump
sN = size(N_total);
sP = size(Power_pump_forward);
if sim.gpu_yes
    R_over_photon = struct( ...
        'pump_forward_absorption' ,zeros([sN,sP(3:end)],'gpuArray'), ...
        'pump_forward_emission'   ,zeros([sN,sP(3:end)],'gpuArray'), ...
        'pump_backward_absorption',zeros([sN,sP(3:end)],'gpuArray'), ...
        'pump_backward_emission'  ,zeros([sN,sP(3:end)],'gpuArray'));
else
    R_over_photon = struct( ...
        'pump_forward_absorption' ,zeros([sN,sP(3:end)]), ...
        'pump_forward_emission'   ,zeros([sN,sP(3:end)]), ...
        'pump_backward_absorption',zeros([sN,sP(3:end)]), ...
        'pump_backward_emission'  ,zeros([sN,sP(3:end)]));
end

if any(strcmp(gain_rate_eqn.pump_direction,{'co','bi'}))
    R_over_photon.pump_forward_absorption = overlap_factor.pump .* cross_sections_pump.absorption .* Power_pump_forward / h * (gain_rate_eqn.pump_wavelength*1e-9) / c;
    R_over_photon.pump_forward_emission   = overlap_factor.pump .* cross_sections_pump.emission   .* Power_pump_forward / h * (gain_rate_eqn.pump_wavelength*1e-9) / c;
end
if any(strcmp(gain_rate_eqn.pump_direction,{'counter','bi'}))
    R_over_photon.pump_backward_absorption = overlap_factor.pump .* cross_sections_pump.absorption .* Power_pump_backward / h * (gain_rate_eqn.pump_wavelength*1e-9) / c;
    R_over_photon.pump_backward_emission   = overlap_factor.pump .* cross_sections_pump.emission   .* Power_pump_backward / h * (gain_rate_eqn.pump_wavelength*1e-9) / c;
end

% ASE and signal
if gain_rate_eqn.include_ASE
    if sim.scalar
        Power_ASE = Power_ASE_forward + Power_ASE_backward;
    else % polarized fields
        Power_ASE = Power_ASE_forward(:,:,1:2:end-1,:,:,:)  + Power_ASE_forward(:,:,2:2:end,:,:,:) + ...
                    Power_ASE_backward(:,:,1:2:end-1,:,:,:) + Power_ASE_backward(:,:,2:2:end,:,:,:);
    end

    if first_backward_before_iterations
        AmAn(diag_idx) = Power_ASE;
    else
        AmAn(diag_idx) = AmAn(diag_idx) + Power_ASE;
    end
end

absorption_integral_mn = sum(AmAn .* (cross_sections.absorption ./ E_photon), 5);
emission_integral_mn   = sum(AmAn .* (cross_sections.emission   ./ E_photon), 5);

% For SMF (single mode only), moving small arrays to CPU is often faster/stabler.
if sim.gpu_yes && length(sim.midx) == 1
    absorption_integral_mn = gather(absorption_integral_mn);
    emission_integral_mn   = gather(emission_integral_mn);

    ov_signal = sgr_gather_if_gpu(overlap_factor.signal);
    N_total_work = sgr_gather_if_gpu(N_total);

    R_over_photon.pump_forward_absorption  = sgr_gather_if_gpu(R_over_photon.pump_forward_absorption);
    R_over_photon.pump_forward_emission    = sgr_gather_if_gpu(R_over_photon.pump_forward_emission);
    R_over_photon.pump_backward_absorption = sgr_gather_if_gpu(R_over_photon.pump_backward_absorption);
    R_over_photon.pump_backward_emission   = sgr_gather_if_gpu(R_over_photon.pump_backward_emission);
else
    ov_signal = overlap_factor.signal;
    N_total_work = N_total;
end

R_over_photon.ASE_signal_absorption = real(sum(absorption_integral_mn .* ov_signal, [3,4]));
R_over_photon.ASE_signal_emission   = real(sum(emission_integral_mn   .* ov_signal, [3,4]));

% In the XPH effective model, eta is a conditional Yb-to-Er-like
% excitation sensitivity. Apply it only to the rate that raises N2;
% solve_Power('pump') retains the unscaled absorption cross section.
eta_transfer = 1;
if isfield(gain_rate_eqn,'pump_to_er_transfer_efficiency') && ...
        ~isempty(gain_rate_eqn.pump_to_er_transfer_efficiency)
    eta_transfer = gain_rate_eqn.pump_to_er_transfer_efficiency;
    if ~isnumeric(eta_transfer) || ~isscalar(eta_transfer) || ...
            ~isfinite(eta_transfer) || eta_transfer<=0 || eta_transfer>1
        error('solve_gain_rate_eqn:PumpTransferEfficiency', ...
            'pump_to_er_transfer_efficiency must be a finite scalar in (0, 1].');
    end
end
total_absorption = eta_transfer .* ...
                    (R_over_photon.pump_forward_absorption + ...
                     R_over_photon.pump_backward_absorption) + ...
                    R_over_photon.ASE_signal_absorption;
total_emission   = (R_over_photon.pump_forward_emission   + R_over_photon.pump_backward_emission) + ...
                    R_over_photon.ASE_signal_emission;

N2 = N_total_work .* total_absorption ./ ...
     (total_absorption + total_emission + 1/gain_rate_eqn.tau);

end

function [Pnext,signal_out] = solve_Power( field_type,isscalar,deltaZ,dx,A_core,num_spatial_modes,sponASE_spatial_modes,overlap_factor,cross_sections,N2,N_total,P0,E_photon,GammaN,FmFnN,Am )
%SOLVE_POWER solves Power(z+deltaZ) for pump, ASE, and signal.
%
%   deltaZ: um
%
% 修正版：
%   1) single-mode / RK4IP 分支不再强制按“第一维是谱维”
%   2) 保留 cross_sections / overlap_factor 原始张量布局
%   3) 将 N2 / N_total 压缩成单模有效密度后做逐点广播

signal_out = [];

% Photon energy in the spontaneous emission
if isequal(field_type,'ASE')
    if isscalar
        E_photon = 2 * E_photon * 1e12 * sponASE_spatial_modes;
    else
        E_photon = E_photon * 1e12 * sponASE_spatial_modes;
    end
end

if isempty(dx) % single mode; with RK4IP
    overlap_factor = sgr_to_double_if_gpu(overlap_factor) .* double(A_core);

    sigma_em  = sgr_to_double_if_gpu(cross_sections.emission);
    sigma_abs = sgr_to_double_if_gpu(cross_sections.absorption);

    % 单模分支里，N2 / N_total 若仍保留横向分布，压缩为有效密度
    N2_eff     = sgr_reduce_singlemode_density(N2, 'N2');
    Ntotal_eff = sgr_reduce_singlemode_density(N_total, 'N_total');

    deltaZ = double(deltaZ);

    gain_term = overlap_factor .* ((sigma_em + sigma_abs) .* N2_eff - sigma_abs .* Ntotal_eff);

    % spontaneous emission
    if isequal(field_type,'ASE')
        E_photon = sgr_expand_like(E_photon, sigma_em, 'E_photon');
        dPdz_spontaneous = overlap_factor .* sigma_em .* N2_eff .* E_photon; % W/THz/um
    else
        dPdz_spontaneous = 0;
    end

    switch field_type
        case 'signal' % amplification factor
            tmp = real(gain_term .* deltaZ);
            tmp(tmp < 0) = 0;
            signal_out = sqrt(tmp);

        otherwise % ASE and pump
            P0 = sgr_expand_like(P0, sigma_em, 'P0');

            if isequal(field_type,'ASE')
                fz = real(gain_term .* P0 + dPdz_spontaneous) .* deltaZ; % W/THz
            else % pump
                fz = real(gain_term .* P0) .* deltaZ; % W
            end
    end

else % multimode; with MPA
    trapz2 = @(x) sum(x,[1,2]) * dx^2;

    cross_section_all = cross_sections.emission + cross_sections.absorption;

    switch field_type
        case 'signal'
            FmFnN2 = trapz2(overlap_factor .* N2);
            signal_out = permute(sum(deltaZ/2 .* (cross_section_all .* FmFnN2 - cross_sections.absorption .* FmFnN) .* Am, 3), [1 2 4 3 5 6 7]);

        case 'ASE'
            if ~isscalar
                P0 = cat(7, P0(:,:,1:2:end-1,:,:,:), P0(:,:,2:2:end,:,:,:));
            end
            diag_idx = sub2ind([num_spatial_modes num_spatial_modes],1:num_spatial_modes,1:num_spatial_modes);
            GammaN2 = trapz2(overlap_factor(:,:,diag_idx) .* N2);
            GammaN  = FmFnN(:,:,diag_idx);
            cs_abs_diag = sgr_diag_mode_cross_sections(cross_sections.absorption, num_spatial_modes);
            cs_emi_diag = sgr_diag_mode_cross_sections(cross_sections.emission, num_spatial_modes);
            cs_all_diag = cs_emi_diag + cs_abs_diag;

            fz = real(GammaN2 .* (cs_all_diag .* P0 + cs_emi_diag .* E_photon) - GammaN .* cs_abs_diag .* P0) .* deltaZ;

        case 'pump'
            GammaN2 = trapz2(overlap_factor .* N2);
            fz = (GammaN2 * cross_section_all - GammaN * cross_sections.absorption) .* P0 .* deltaZ;
    end
end

if isequal(field_type,'signal')
    Pnext = [];
else
    if size(fz,6) == 1
        Pnext = P0 + fz;
    else
        fz(:,:,:,:,:,1,:) = fz(:,:,:,:,:,1,:) / 2;
        if size(P0,6) == 1
            Pnext = repmat(P0,1,1,1,1,1,size(fz,6),1);
        else
            Pnext = P0;
        end
        Pnext(:,:,:,:,:,2:end,:) = P0(:,:,:,:,:,1,:) + cumsum(fz(:,:,:,:,:,1:end-1,:),6) + fz(:,:,:,:,:,2:end,:) / 2;
    end

    if size(P0,7) == 2
        recovery_idx = [(1:num_spatial_modes); (1:num_spatial_modes)+num_spatial_modes];
        recovery_idx = recovery_idx(:);

        Pnext = cat(3, Pnext(:,:,:,:,:,:,1), Pnext(:,:,:,:,:,:,2));
        Pnext = Pnext(:,:,recovery_idx,:,:,:);
    end
end

end

function cs_diag = sgr_diag_mode_cross_sections(cs, num_spatial_modes)
% A wavelength-only cross section has singleton modal axes and broadcasts
% over all ASE modes. Do not index absent modal entries.
if size(cs,3) == 1 && size(cs,4) == 1
    cs_diag = cs;
    return;
end
if size(cs,4) == 1
    cs_diag = cs(:,:,1:num_spatial_modes,1,:);
    return;
end
cs_diag = cs(:,:,1:num_spatial_modes,1,:);
cs_diag(:) = 0;
for mi = 1:num_spatial_modes
    cs_diag(:,:,mi,1,:) = cs(:,:,mi,mi,:);
end
end

function x = sgr_to_double_if_gpu(x)
    if isa(x, 'gpuArray')
        x = gather(x);
    end
    x = double(x);
end

function x = sgr_gather_if_gpu(x)
    if isa(x, 'gpuArray')
        x = gather(x);
    end
end

function y = sgr_reduce_singlemode_density(x, name)
% 将单模分支里仍然保留的横向密度分布压缩成有效密度标量

    x = sgr_to_double_if_gpu(x);

    if isempty(x)
        error('solve_gain_rate_eqn:EmptyInput', '%s is empty.', name);
    end

    if isscalar(x)
        y = x;
        return;
    end

    % 当前工程里，N2 / N_total 在 single-mode RK4IP 分支下
    % 实际上常常还是横向分布（如 400x400）。
    % 这里压缩为单模有效平均密度。
    y = mean(x(:));
end

function y = sgr_expand_like(x, ref, name)
% 将标量/向量/较低维数组调整为可与 ref 做隐式广播的形状

    x   = sgr_to_double_if_gpu(x);
    ref = sgr_to_double_if_gpu(ref);

    if isempty(x)
        error('solve_gain_rate_eqn:EmptyInput', '%s is empty.', name);
    end

    if isscalar(x)
        y = x;
        return;
    end

    if isequal(size(x), size(ref))
        y = x;
        return;
    end

    ndRef = ndims(ref);
    nSpec = size(ref, ndRef);

    % 频谱向量 -> 放到 ref 的最后一维
    if isvector(x) && numel(x) == nSpec
        y = reshape(x(:), [ones(1, ndRef-1), nSpec]);
        return;
    end

    % 允许类似 1x1x1x1xN 或 1xN 这类“本质是一条谱线”的数组
    if numel(x) == nSpec
        y = reshape(x, [ones(1, ndRef-1), nSpec]);
        return;
    end

    % 若最后一维已经是谱维，且其余维可隐式扩展，则直接保留
    sx = size(x);
    if numel(sx) <= ndRef && sx(end) == nSpec
        y = x;
        return;
    end

    error('solve_gain_rate_eqn:UnsupportedShape', ...
        '%s has unsupported size %s for single-mode solve_Power.', ...
        name, mat2str(size(x)));
end
