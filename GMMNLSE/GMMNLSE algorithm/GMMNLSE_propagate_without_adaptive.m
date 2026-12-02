function foutput = GMMNLSE_propagate_without_adaptive(fiber, initial_condition, sim, gain_rate_eqn)
%GMMNLSE_PROPAGATE_WITHOUT_ADAPTIVE
% 非自适应步进统一实现（修正版）
%
% 关键修复：
%   1) 尊重调用端显式指定的 sim.step_method
%   2) 不再“多模必强制 MPA”
%   3) 当 passive + RK4IP 时，不再初始化 GPU kernel
%   4) 让 GRIN 段可以真正走“non-adaptive RK4IP”路线
%
% 说明：
%   当前仓库里的被动 non-adaptive stepping caller 只有最小版
%   SteppingCaller_no_adaptive，它只支持 RK4IP 的数值 D。
%   所以这里必须让 passive GRIN 保持 RK4IP，而不是被偷偷改成 MPA。

%% (0) 只取最后一个输入场；保留 CPU 备份
if ndims(initial_condition.fields) == 3
    initial_condition.fields = initial_condition.fields(:,:,end);
end
initial_condition_cpu = initial_condition;
if isa(initial_condition_cpu.fields,'gpuArray')
    initial_condition_cpu.fields = gather(initial_condition_cpu.fields);
end
initial_condition_cpu.fields = double(initial_condition_cpu.fields);

%% (1) 选择固定步长算法 —— 尊重显式 step_method
if isfield(sim,'step_method') && ~isempty(sim.step_method)
    sm = upper(string(sim.step_method));
    if any(sm == ["RK4IP","SSFM"])
        sim.step_method = 'RK4IP';
    else
        sim.step_method = 'MPA';
    end
else
    if length(sim.midx) == 1
        sim.step_method = 'RK4IP';
    else
        sim.step_method = 'MPA';
    end
end

if strcmpi(sim.step_method,'MPA')
    if ~isfield(sim,'MPA') || ~isfield(sim.MPA,'M') || isempty(sim.MPA.M)
        sim.MPA.M = 8;
    end
    sim.MPA.M = ceil(abs(sim.MPA.M)/2)*2;
    if ~isfield(sim.MPA,'coeff') || isempty(sim.MPA.coeff)
        sim.MPA.coeff = permute(MPA_AM_coeff(sim.MPA.M),[1,3,2]);
    end
end

%% (2) 步长 / 保存点一致性检查
if sim.save_period == 0
    sim.save_period = fiber.L0;
end

num_zSteps          = fiber.L0 / sim.deltaZ;
num_zPoints_persave = sim.save_period / sim.deltaZ;
num_saveSteps       = fiber.L0 / sim.save_period;

if rem(num_zSteps,1) && rem(num_zSteps+eps(num_zSteps),1) && rem(num_zSteps-eps(num_zSteps),1)
    error('GMMNLSE_propagate:SizeIncommemsurateError', ...
        'Large step = %g m, fiber length = %g m 不可整除。', sim.deltaZ, fiber.L0);
else
    num_zSteps = round(num_zSteps);
end

if rem(num_zPoints_persave,1) && rem(num_zPoints_persave+eps(num_zPoints_persave),1) && rem(num_zPoints_persave-eps(num_zPoints_persave),1)
    error('GMMNLSE_propagate:SizeIncommemsurateError', ...
        'Large step = %g m, save period = %g m 不可整除。', sim.deltaZ, sim.save_period);
else
    num_zPoints_persave = round(num_zPoints_persave);
end

if rem(num_saveSteps,1) && rem(num_saveSteps+eps(num_saveSteps),1) && rem(num_saveSteps-eps(num_saveSteps),1)
    error('GMMNLSE_propagate:SizeIncommemsurateError', ...
        'save period = %g m, fiber length = %g m 不可整除。', sim.save_period, fiber.L0);
else
    num_saveSteps = round(num_saveSteps);
end

%% (3) 维度检查 & 偏振展开
check_nummodes(sim, fiber, initial_condition.fields);
[Nt, num_modes, ~] = size(initial_condition.fields);
num_spatial_modes = size(fiber.SR,1);
fiber = betas_expansion_including_polarization_modes(sim, fiber, num_modes);

%% (4) 只在“确实需要 CUDA kernel”的情况下初始化 GPU kernel
% 对 passive + RK4IP + SteppingCaller_no_adaptive，这一步根本不需要。
needCudaKernel = false;
if sim.gpu_yes
    if strcmpi(sim.step_method,'MPA')
        needCudaKernel = true;
    end
    if sim.gain_model == 2
        needCudaKernel = true;
    end
end

if needCudaKernel
    % The original fixed rate-gain MPA caller uses the ordinary SRSK ABI,
    % unlike the adaptive GaussianGain-family compatibility caller.
    sim.original_rate_gain_stepper = (sim.gain_model == 2);
    try
        [sim.gpuDevice.Device, ...
         sim.cuda_SRSK, sim.cuda_num_operations_SRSK, ...
         sim.cuda_sponRS, sim.cuda_num_operations_sponRS, ...
         sim.cuda_MPA_psi_update] = setup_stepping_kernel(sim, Nt, num_modes);
    catch ME
        if sim.gain_model == 2
            % A silent CPU fallback would leave the rate-gain caller with
            % gpuArray inputs and no valid CUDA kernel; reject the run.
            rethrow(ME);
        end
        warning('GPU kernel 初始化失败，将继续运行（可能退回 CPU 内核）。');
        sim.gpu_yes = false;
    end
end

%% (5) 频域、色散算子
dt         = double(initial_condition.dt);
omegas_cpu = 2*pi*ifftshift(linspace(-floor(Nt/2), floor((Nt-1)/2), Nt))' / (Nt*dt);
[D_op, sim] = calc_D_op(fiber, sim, Nt, dt, omegas_cpu, initial_condition.fields);

protoF   = initial_condition.fields;
castLike = @(x) cast_backend_like_local(x, protoF);
omegas   = castLike(omegas_cpu);

if isnumeric(D_op)
    D_op = castLike(D_op);
end

%% (6) 非线性常数 prefactor
c = 2.99792458e-4;
if ~isfield(fiber,'n2') || isempty(fiber.n2)
    fiber.n2 = 2.3e-20;
end
prefactor = 1i * fiber.n2 * (omegas + 2*pi*sim.f0) / c;
prefactor = castLike(prefactor);

%% (7) 预计算 D
if strcmpi(sim.step_method,'RK4IP')
    % 数值矩阵，给 SteppingCaller_no_adaptive 用
    D = D_op * sim.deltaZ / 2;
else
    % MPA 用结构体
    sim.small_deltaZ = sim.deltaZ / sim.MPA.M;
    z = sim.small_deltaZ * permute((0:sim.MPA.M)', [2,3,1]);
    Dz = D_op .* z;
    D = struct('pos', exp(Dz), 'neg', exp(-Dz));
end

%% (8) 拉曼响应 / 自发拉曼
if ~isfield(fiber,'material') || isempty(fiber.material)
    fiber.material = 'silica';
end
[fiber, haw, hbw] = Raman_model(fiber, sim, Nt, dt);
haw = castLike(haw);
hbw = castLike(hbw);

sim.include_sponRS = (sim.Raman_model ~= 0 && isfield(sim,'include_sponRS') && sim.include_sponRS);
fixedSegmentLegacySponRS = isfield(sim,'sponRS_noise_route') && ...
    ~isempty(sim.sponRS_noise_route);
if fixedSegmentLegacySponRS
    noiseRoute=char(string(sim.sponRS_noise_route));
    if ~strcmp(noiseRoute,'fixed_segment_legacy_sponRS') || ...
            sim.gain_model~=2 || ~strcmpi(sim.step_method,'MPA') || ...
            ~sim.include_sponRS
        error('GMMNLSE_propagate_without_adaptive:InvalidSponRSNoiseRoute', ...
            ['fixed_segment_legacy_sponRS requires rate-equation MPA ' ...
             'gain with spontaneous Raman enabled.']);
    end
    if sim.pulse_centering
        error('GMMNLSE_propagate_without_adaptive:FixedSponRSCentering', ...
            'Fixed-segment Raman noise requires pulse_centering=false.');
    end
    if ~isscalar(sim.num_photon_noise_per_bin) || ...
            sim.num_photon_noise_per_bin~=0
        error('GMMNLSE_propagate_without_adaptive:FixedSponRSShotNoise', ...
            ['Fixed-segment Raman noise refuses input photon shot noise ' ...
             'to avoid doubled vacuum sources.']);
    end
end
if sim.include_sponRS
    % spontaneous_Raman returns a two-element cell array: the field-noise
    % amplitude and the thermal/Stokes occupation. Cast each array, not the
    % cell container (MATLAB cannot cast a cell "like" a numeric field).
    sponRS_prefactor = cellfun(castLike, spontaneous_Raman(Nt, dt, sim), ...
        'UniformOutput', false);
    haw_sponRS = castLike(1i*imag(haw));
    haw_sponRS(1:ceil(Nt/2)) = -haw_sponRS(1:ceil(Nt/2));
    hbw_sponRS = [];
    if ~isempty(hbw)
        hbw_sponRS = castLike(1i*imag(hbw));
        hbw_sponRS(1:ceil(Nt/2)) = -hbw_sponRS(1:ceil(Nt/2));
    end
else
    sponRS_prefactor = castLike(0);
    haw_sponRS = [];
    hbw_sponRS = [];
end

%% (9) 张量
[SK_info, SRa_info, SRb_info] = calc_SRSK(fiber, sim, num_spatial_modes);

%% (10) 噪声 & 频域窗
initial_condition.fields = include_shot_noise(sim, omegas_cpu, Nt, dt, initial_condition.fields);
if isfield(sim,'disable_damped_freq_window') && ...
        logical(sim.disable_damped_freq_window)
    sim.damped_freq_window = castLike(ones(Nt,1));
else
    sim.damped_freq_window = castLike(create_damped_freq_window(Nt));
end
if fixedSegmentLegacySponRS
    % One nominal one-photon/bin realization per entire gain traversal.
    % Share it across the MPA planes and every z step; no z history is kept.
    % This is the legacy Raman-only operator, NOT Chen-Wise Eq. (1)/(2).
    sim.fixed_sponRS_A_t=make_fixed_segment_sponRS_local( ...
        sponRS_prefactor{1},Nt,num_modes,sim.MPA.M,sim.gpu_yes);
end

%% (11) 保存点
save_points = int64(num_saveSteps + 1);
num_zPoints = num_zSteps + 1;

%% (12) 主流程
run_start = tic;

use_gain_struct = (sim.gain_model == 2) && ~isempty(gain_rate_eqn) && isstruct(gain_rate_eqn);

if use_gain_struct
    % ------- 速率方程增益 -------
    first_iteration = ~isfield(gain_rate_eqn,'saved_data') || isempty(gain_rate_eqn.saved_data);
    isLinOsc = isfield(gain_rate_eqn,'linear_oscillator') && logical(gain_rate_eqn.linear_oscillator);

    if isLinOsc && first_iteration
        if isfield(gain_rate_eqn,'tol') && ~isempty(gain_rate_eqn.tol)
            gain_rate_eqn.tol = min(gain_rate_eqn.tol*10, 0.01);
        end
    end

    if isLinOsc && ~first_iteration
        fn_rategain = 'SteppingCaller_rategain_linear_oscillator';
    else
        fn_rategain = 'SteppingCaller_rategain';
    end

    saved_in = [];
    if isfield(gain_rate_eqn,'saved_data') && ~isempty(gain_rate_eqn.saved_data)
        saved_in = gain_rate_eqn.saved_data;
    end

    [A_out, T_delay_out, Power, N2, saved_data] = feval(fn_rategain, ...
        sim, gain_rate_eqn, ...
        num_zPoints, save_points, num_zPoints_persave, ...
        initial_condition, ...
        prefactor, ...
        SRa_info, SRb_info, SK_info, ...
        omegas, D, ...
        haw, hbw, ...
        haw_sponRS, hbw_sponRS, sponRS_prefactor, ...
        saved_in);

else
    % ------- 被动 / 高斯增益 -------
    % 当前仓库只有最小版 SteppingCaller_no_adaptive，且只支持 RK4IP。
    if ~strcmpi(sim.step_method,'RK4IP')
        error('GMMNLSE_propagate_without_adaptive:PassiveMPAUnsupported', ...
            ['当前仓库里的被动 non-adaptive 路径只实现了 RK4IP 版；' ...
             '多模 passive MPA 步进器尚未实现。']);
    end

    if ~(exist('SteppingCaller_no_adaptive.m','file') || exist('SteppingCaller_no_adaptive','file'))
        error('GMMNLSE_propagate_without_adaptive:MissingPassiveStepper', ...
            '未找到 SteppingCaller_no_adaptive。');
    end

    Power = struct();
    N2 = [];
    saved_data = [];

    try
        [A_out, T_delay_out] = SteppingCaller_no_adaptive( ...
            sim, ...
            num_zPoints, save_points, num_zPoints_persave, ...
            initial_condition, ...
            prefactor, ...
            SRa_info, SRb_info, SK_info, ...
            omegas, D, ...
            haw, hbw, ...
            haw_sponRS, hbw_sponRS, sponRS_prefactor);
    catch MEna
        error('[PASSIVE] non-adaptive SteppingCaller failed: %s', MEna.message);
    end
end

%% (13) 计时
fulltime = toc(run_start);

%% (14) 输出结构
foutput = struct( ...
    'z', sim.save_period*(0:num_saveSteps)', ...
    'fields', A_out, ...
    'dt', initial_condition.dt, ...
    'betas', sim.betas, ...
    'seconds', fulltime, ...
    't_delay', T_delay_out, ...
    'Power', Power);

if use_gain_struct
    if isfield(gain_rate_eqn,'export_N2') && gain_rate_eqn.export_N2
        foutput.N2 = N2;
    end
    if isfield(gain_rate_eqn,'reuse_data') && gain_rate_eqn.reuse_data
        foutput.saved_data = saved_data;
    end
end
end

function y = cast_backend_like_local(x, prototype)
% MATLAB cast(...,'like',gpuArray) does not move CPU data to the device.
if isa(prototype,'gpuArray')
    if ~isa(x,'gpuArray'), x=gpuArray(x); end
    y=cast(x,classUnderlying(prototype));
else
    if isa(x,'gpuArray'), x=gather(x); end
    y=cast(x,class(prototype));
end
end

function A_t=make_fixed_segment_sponRS_local(amplitude,Nt,num_modes,mpaM,gpuYes)
if gpuYes
    if ~isa(amplitude,'gpuArray'), amplitude=gpuArray(amplitude); end
    amplitude=double(amplitude);
    spectral=amplitude.*sqrt(abs(randn(Nt,num_modes,'gpuArray'))).* ...
        exp(1i*2*pi*rand(Nt,num_modes,'gpuArray'));
else
    if isa(amplitude,'gpuArray'), amplitude=gather(amplitude); end
    amplitude=double(amplitude);
    spectral=amplitude.*sqrt(abs(randn(Nt,num_modes))).* ...
        exp(1i*2*pi*rand(Nt,num_modes));
end
A_t_one_plane=fft(spectral,[],1);
A_t=repmat(reshape(A_t_one_plane,Nt,1,num_modes),1,mpaM+1,1);
end
