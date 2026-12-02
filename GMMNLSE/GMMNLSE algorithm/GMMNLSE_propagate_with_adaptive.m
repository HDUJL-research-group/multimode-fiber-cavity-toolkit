function foutput = GMMNLSE_propagate_with_adaptive(fiber, initial_condition, sim, gain_rate_eqn)
verbose = isfield(sim,'propagator_verbose') && logical(sim.propagator_verbose);
if verbose, fprintf('[GWA] file: %s\n', mfilename('fullpath')); drawnow('limitrate'); end
if verbose, fprintf('[GWA] enter: preparing for SteppingCaller_adaptive...\n'); drawnow('limitrate'); end

%GMMNLSE_PROPAGATE_WITH_ADAPTIVE Propagate an initial multimode pulse 
%through an arbitrary distance of an optical fiber with an adaptive-step 
%method.
%
% （原大段说明注释保持不变，这里略）

%% ------------------------------------------------------------------------
%% 只保留 initial_condition 的最后一帧
initial_condition.fields = initial_condition.fields(:,:,end);

%% ---- 保护 gain_rate_eqn 结构，避免后面访问缺字段时报错 ----
if nargin < 4 || isempty(gain_rate_eqn) || ~isstruct(gain_rate_eqn)
    gain_rate_eqn = struct();
end

def = struct( ...
    'export_N2',    false, ...
    'export_every', 1, ...
    'export_gain',  false, ...
    'export_ASE',   false, ...
    'reuse_data',   false, ...
    'saved_data',   struct() );
fn = fieldnames(def);
for k = 1:numel(fn)
    f = fn{k};
    if ~isfield(gain_rate_eqn, f)
        gain_rate_eqn.(f) = def.(f);
    end
end

%% ---- 统一 gain_model 语义，并决定本段是否使用 rate-gain ----
if ~isfield(sim,'gain_model') || isempty(sim.gain_model)
    sim.gain_model = 0;
end
if ~isfield(fiber,'gain_model') || isempty(fiber.gain_model)
    fiber.gain_model = sim.gain_model;   % 向后兼容：fiber 没写就跟 sim
end

sim_gain_orig   = sim.gain_model;           % 本段调用时外层给的设置
is_passive_fiber = (fiber.gain_model == 0);

% 只有“全局开 rate-gain 且 当前 fiber 不是被动段”时才用速率方程增益
use_rate_gain = (sim_gain_orig == 2) && ~is_passive_fiber;

% 对于被动段（例如 GRIN），如果外层 sim.gain_model=2，则在本段内部强制改成 0
if is_passive_fiber && sim_gain_orig == 2
    if verbose
        fprintf('[GWA] NOTE: passive fiber (gain_model=0) with sim.gain_model=2 -> ');
        fprintf('using passive propagation (Gaussian/no-gain) for this segment.\n');
    end
    sim.gain_model = 0;
else
    sim.gain_model = sim_gain_orig;
end

%% ---- 选择步进算法：单模 -> RK4IP，多模 -> MPA（尊重 sim.step_method） ----
if isfield(sim,'step_method') && ~isempty(sim.step_method)
    sm = upper(string(sim.step_method));
    if any(sm == ["RK4IP","SSFM"])
        sim.step_method = 'RK4IP';
    else
        sim.step_method = 'MPA';
    end
else
    if numel(sim.midx) == 1
        sim.step_method = 'RK4IP';
    else
        sim.step_method = 'MPA';
    end
end

if strcmpi(sim.step_method,'MPA')
    if ~isfield(sim,'MPA') || ~isfield(sim.MPA,'M') || isempty(sim.MPA.M)
        sim.MPA.M = 4;
    end
    sim.MPA.M = ceil(abs(sim.MPA.M)/2)*2;
    sim.MPA.coeff = permute(MPA_AM_coeff(sim.MPA.M),[1,3,2]);
end

%% ---- 检查 save_period 是否与 L0 整除 ----
if sim.save_period == 0
    sim.save_period = fiber.L0;
end
num_saves_total = fiber.L0 / sim.save_period;
if rem(num_saves_total,1) && rem(num_saves_total+eps(num_saves_total),1) && rem(num_saves_total-eps(num_saves_total),1)
    error('GMMNLSE_propagate:SizeIncommemsurateError', ...
          'The save period is %f m and the fiber length is %f m, which are not commensurate', ...
          sim.save_period, fiber.L0);
else
    num_saves_total = round(num_saves_total);
end

%% ---- 模数检查 ----
check_nummodes(sim, fiber, initial_condition.fields);

%% ---- 基本尺寸 ----
[Nt, num_modes, ~] = size(initial_condition.fields);
num_spatial_modes = size(fiber.SR,1);

%% ---- 若有极化，则扩展 betas ----
fiber = betas_expansion_including_polarization_modes(sim,fiber,num_modes);

%% ---- GPU 相关设置 ----
if sim.gpu_yes
    [sim.gpuDevice.Device,...
     sim.cuda_SRSK,sim.cuda_num_operations_SRSK,...
     sim.cuda_sponRS,sim.cuda_num_operations_sponRS,...
     sim.cuda_MPA_psi_update] = setup_stepping_kernel(sim,Nt,num_modes);
end

%% ---- 时间步长（保留设备类型）----
if sim.gpu_yes
    dt = gpuArray(initial_condition.dt);
else
    dt = initial_condition.dt;
end

%% ---- 统一 sim.betas 的精度和设备，与场一致 ----
if isa(initial_condition.fields,'gpuArray')
    try
        ty = classUnderlying(initial_condition.fields);
    catch
        ty = class(gather(initial_condition.fields));
    end
else
    ty = class(initial_condition.fields);
end

if isfield(sim,'betas') && ~isempty(sim.betas)
    btmp = sim.betas;
    if isa(btmp,'gpuArray')
        try
            btmp = gather(btmp);
        catch ME
            error(['GMMNLSE:BadSimBetasGPU', ...
                   ' -> sim.betas is a stale gpuArray handle. ', ...
                   'Do not carry gpuArray in sim.betas across calls. (%s)'], ME.message);
        end
    end
    b = btmp(:);
    b = feval(ty, b);                  % cast to field precision
    if sim.gpu_yes
        b = gpuArray(b);               % fresh copy on GPU if needed
    end
    sim.betas = b;
end

%% ---- 频率轴 (1/ps) ----
omegas = 2*pi*ifftshift(linspace(-floor(Nt/2), floor((Nt-1)/2), Nt))'/(Nt*dt);

%% Dispersion operator
[D_op,sim] = calc_D_op(fiber,sim,Nt,dt,omegas,initial_condition.fields);

% 判断是否强制无损
force_lossless = isfield(fiber,'lossless') && fiber.lossless;

% ---- Linear loss policy: fold loss into D_op once & only once ----
[D_op,alpha_eff,alpha_dBkm] = enforce_linear_loss_policy(D_op,fiber,force_lossless);
if verbose && isfield(sim,'debug') && sim.debug
    fprintf('[LOSS] alpha_eff = %.3g 1/m  (%.3g dB/km)  [force_lossless=%d]\n', ...
        alpha_eff, alpha_dBkm, force_lossless);
end
% ------------------------------------------------------------------


%% ---- 非线性前因子 ----
c = 2.99792458e-4; % m/ps
if ~isfield(fiber,'n2') || isempty(fiber.n2)
    fiber.n2 = 2.3e-20; % m^2/W
end
prefactor = 1i*fiber.n2*(omegas+2*pi*sim.f0)/c; % m/W

%% ---- Raman 响应 ----
if ~isfield(fiber,'material') || isempty(fiber.material)
    fiber.material = 'silica';
end
[fiber,haw,hbw] = Raman_model(fiber,sim,Nt,dt);

%% ---- 自发 Raman ----
if ~isfield(sim,'include_sponRS') || isempty(sim.include_sponRS)
    sim.include_sponRS = false;
end
sim.include_sponRS = (sim.Raman_model ~= 0) && logical(sim.include_sponRS);

if sim.include_sponRS
    sponRS_prefactor = spontaneous_Raman(Nt,dt,sim);
    haw_sponRS = haw; haw_sponRS = 1i*imag(haw_sponRS); haw_sponRS(1:ceil(Nt/2)) = -haw_sponRS(1:ceil(Nt/2));
    hbw_sponRS = haw; hbw_sponRS = 1i*imag(hbw_sponRS); hbw_sponRS(1:ceil(Nt/2)) = -hbw_sponRS(1:ceil(Nt/2));
else
    sponRS_prefactor = 0;
    haw_sponRS = [];
    hbw_sponRS = [];
end

%% ---- Gaussian gain（只在 gain_model=1 时真正启用）----
if sim.gain_model == 1
    [G,saturation_parameter] = Gaussian_gain(fiber,sim,omegas);
else
    % 无增益或 rate-gain：这里把 G 置零，saturation_parameter 给一个“无穷大”强度，数值上等效于没有饱和增益
    G = 0;
    saturation_parameter = struct();
    saturation_parameter.saturation_intensity = Inf;
    saturation_parameter.saturation_energy    = Inf;
end

%% ---- 重叠张量 ----
[SK_info, SRa_info, SRb_info] = calc_SRSK(fiber,sim,num_spatial_modes);

% The low-memory Kerr map is deliberately opt-in and limited to the
% passive-TMF scalar MPA route.  Merely having SK_info.NLmap must not alter
% the established CUDA/CPU path.  The stepper performs a second, local
% schema check before using the map.
if isfield(sim,'kerr_nlmap_route') && ~isempty(sim.kerr_nlmap_route)
    nlmapRoute = lower(char(string(sim.kerr_nlmap_route)));
    if ~strcmp(nlmapRoute,'strict_chunked_v1')
        error('GMMNLSE_propagate_with_adaptive:UnknownKerrNLmapRoute', ...
            'Unsupported kerr_nlmap_route "%s".',nlmapRoute);
    end
    validate_strict_passive_tmf_nlmap_local( ...
        sim,initial_condition.fields,SK_info,num_modes,use_rate_gain);
    sim.NLmap = SK_info.NLmap;
    if isfield(sim,'kerr_ordered_ablation') && ...
            ~isempty(sim.kerr_ordered_ablation)
        exactOrdered=isfield(sim,'exact_ordered_scalar_overlap') && ...
            ~isempty(sim.exact_ordered_scalar_overlap) && ...
            logical(sim.exact_ordered_scalar_overlap);
        if ~exactOrdered
            error('GMMNLSE_propagate_with_adaptive:KerrAblationNeedsOrderedMap', ...
                ['kerr_ordered_ablation requires the validated exact-ordered ' ...
                 'scalar passive-TMF route.']);
        end
        [sim.NLmap,sim.kerr_ordered_ablation_audit]= ...
            kerr_nlmap_apply_ordered_ablation( ...
                sim.NLmap,sim.kerr_ordered_ablation);
    end
end

%% ---- 单光子噪声（可选）----
initial_condition.fields = include_shot_noise(sim,omegas,Nt,dt,initial_condition.fields);

%% ---- 阻尼窗 ----
if ~isfield(sim,'damped_freq_window')
    sim.damped_freq_window = [];
end

%% ---- 保存点 ----
save_points = int64(num_saves_total + 1);
save_z      = double(0:save_points-1)'*sim.save_period;

%% ------------------------------------------------------------------------
%% 运行步进
run_start = tic;

if use_rate_gain
    % === 速率方程增益，只在有增益的 EYDF 段启用 ===
    if sim.gpu_yes && num_modes > 1 ...
            && isfield(gain_rate_eqn,'cross_sections') && isstruct(gain_rate_eqn.cross_sections)
        gain_rate_eqn.cross_sections        = structfun(@(c) gpuArray(c),gain_rate_eqn.cross_sections,'UniformOutput',false);
        if isfield(gain_rate_eqn,'overlap_factor') && isfield(gain_rate_eqn.overlap_factor,'signal')
            gain_rate_eqn.overlap_factor.signal = gpuArray(gain_rate_eqn.overlap_factor.signal);
        end
        if isfield(gain_rate_eqn,'N_total')
            gain_rate_eqn.N_total = gpuArray(gain_rate_eqn.N_total);
        end
        if isfield(gain_rate_eqn,'FmFnN')
            gain_rate_eqn.FmFnN = gpuArray(gain_rate_eqn.FmFnN);
        end
        if isfield(gain_rate_eqn,'GammaN')
            gain_rate_eqn.GammaN = gpuArray(gain_rate_eqn.GammaN);
        end
    end

    [A_out,Power,...
     save_z,save_deltaZ,...
     T_delay_out,...
     N2] = SteppingCaller_adaptive_rategain(sim,gain_rate_eqn,...
                                            save_z,save_points,...
                                            initial_condition,...
                                            prefactor,...
                                            omegas, D_op,...
                                            SK_info, SRa_info, SRb_info,...
                                            haw, hbw,...
                                            haw_sponRS, hbw_sponRS, sponRS_prefactor);
else
    % === 非 rate-gain：Gaussian gain 或完全被动 ===
    [A_out,...
     save_z,save_deltaZ,...
     T_delay_out] = SteppingCaller_adaptive(sim,...
                                            G, saturation_parameter,...
                                            save_z,save_points,...
                                            initial_condition,...
                                            prefactor,...
                                            D_op,...
                                            SK_info, SRa_info, SRb_info,...
                                            haw, hbw,...
                                            haw_sponRS, hbw_sponRS, sponRS_prefactor);
end

%% ---- 结束计时 ----
if sim.gpu_yes
    if isfield(sim,'betas'), sim.betas = gather(sim.betas); end
    wait(sim.gpuDevice.Device);
end
fulltime = toc(run_start);

%% ---- 输出 ----
foutput = struct('z',       save_z,...
                 'deltaZ',  save_deltaZ,...
                 'fields',  A_out,...
                 'dt',      initial_condition.dt,...
                 'betas',   sim.betas,...
                 'seconds', fulltime,...
                 't_delay', T_delay_out);

if use_rate_gain
    foutput.Power = Power;
    if isfield(gain_rate_eqn,'export_N2') && gain_rate_eqn.export_N2
        foutput.N2 = N2;
    end
end

end % ===== main function =====

function validate_strict_passive_tmf_nlmap_local( ...
        sim,fields,SK_info,num_modes,use_rate_gain)
exactOrdered = isfield(sim,'exact_ordered_scalar_overlap') && ...
    ~isempty(sim.exact_ordered_scalar_overlap) && ...
    logical(sim.exact_ordered_scalar_overlap);
allowedStepper=strcmpi(sim.step_method,'MPA') || ...
    (strcmpi(sim.step_method,'RK4IP') && exactOrdered);
if use_rate_gain || sim.gain_model~=0 || ~allowedStepper || ...
        ~sim.scalar || ~ismember(num_modes,[2 3]) || ...
        ~isfield(sim,'kerr_nlmap_scope') || ...
        ~strcmp(char(string(sim.kerr_nlmap_scope)),'passive_tmf')
    error('GMMNLSE_propagate_with_adaptive:InvalidKerrNLmapScope', ...
        ['strict_chunked_v1 is restricted to the current two-/three-mode scalar ' ...
         'passive-TMF MPA or exact-ordered RK4IP propagation.']);
end
if isa(fields,'gpuArray')
    fieldClass=classUnderlying(fields);
else
    fieldClass=class(fields);
end
if isa(fields,'gpuArray')~=logical(sim.gpu_yes)
    error('GMMNLSE_propagate_with_adaptive:KerrNLmapBackend', ...
        'strict_chunked_v1 field residency does not match sim.gpu_yes.');
end
if ~strcmp(fieldClass,'double')
    error('GMMNLSE_propagate_with_adaptive:KerrNLmapPrecision', ...
        'strict_chunked_v1 currently accepts double fields only.');
end
if ~isfield(SK_info,'NLmap') || ~isstruct(SK_info.NLmap)
    error('GMMNLSE_propagate_with_adaptive:MissingKerrNLmap', ...
        'calc_SRSK did not return the required NLmap.');
end
M=SK_info.NLmap;
required={'schema','k','l','m','C','num_modes','source_nnz', ...
    'gpu_pair_compression','cuda_pair_expansion_applied', ...
    'ordered_terms_preserved'};
expectedPairCompression=logical(sim.gpu_yes) && ~exactOrdered;
if ~all(isfield(M,required)) || ...
        ~strcmp(M.schema,'mmtools_kerr_nlmap_v1') || ...
        double(M.num_modes)~=num_modes || ...
        size(M.C,1)~=numel(M.k) || size(M.C,2)~=num_modes || ...
        numel(M.l)~=numel(M.k) || numel(M.m)~=numel(M.k) || ...
        double(M.source_nnz)~=numel(SK_info.SK) || ...
        logical(M.gpu_pair_compression)~=expectedPairCompression || ...
        logical(M.cuda_pair_expansion_applied)~=expectedPairCompression || ...
        logical(M.ordered_terms_preserved)~=exactOrdered
    error('GMMNLSE_propagate_with_adaptive:InvalidKerrNLmap', ...
        'NLmap schema, dimensions, source count, or backend semantics mismatch.');
end
idx=[double(M.k(:));double(M.l(:));double(M.m(:))];
if isempty(idx) || any(~isfinite(idx)) || any(idx<1) || ...
        any(idx>num_modes) || any(idx~=round(idx)) || ...
        nnz(M.C)==0 || any(~isfinite(nonzeros(M.C)))
    error('GMMNLSE_propagate_with_adaptive:InvalidKerrNLmapValues', ...
        'NLmap contains empty, non-finite, or out-of-range values.');
end
end

% ========================================================================
% helper: 统一处理线性损耗，把它折叠进 D_op
% ========================================================================
function [D_op_fixed,alpha_eff,alpha_dBkm] = enforce_linear_loss_policy(D_op,fiber,force_lossless)
% 统一处理线性损耗：
% - 如果 force_lossless = true：强制无损，去掉 D_op 的实部
% - 否则：根据 fiber.alpha / alpha_dB_per_* 覆盖 D_op 的实部

    if nargin < 3
        force_lossless = false;
    end

    % ---------- 情况 1：强制无损（给 GRIN 段用） ----------
    if force_lossless
        D_op_fixed = 1i*imag(D_op);   % 只保留纯虚部（纯色散）
        alpha_eff  = 0;
        alpha_dBkm = 0;
        return;
    end

    % ---------- 情况 2：正常情况，按 fiber 参数设损耗 ----------
    % D_op 中本来的等效损耗
    alpha_in = -2*median(real(D_op(:)));   % 1/m

    % 目标损耗（优先级：alpha_dB_per_km > alpha_dB_per_m > alpha）
    alpha_target = [];
    if isfield(fiber,'alpha_dB_per_km') && ~isempty(fiber.alpha_dB_per_km)
        alpha_target = (fiber.alpha_dB_per_km / 4.343) / 1e3;  % dB/km -> 1/m
    elseif isfield(fiber,'alpha_dB_per_m') && ~isempty(fiber.alpha_dB_per_m)
        alpha_target = (fiber.alpha_dB_per_m / 4.343);         % dB/m  -> 1/m
    elseif isfield(fiber,'alpha') && ~isempty(fiber.alpha)
        alpha_target = fiber.alpha;                             % already 1/m
    end

    if ~isempty(alpha_target)
        % 调整 D_op 的实部：删除原有 alpha_in，再写入 alpha_target
        D_op_fixed = (D_op + alpha_in/2) - alpha_target/2;
        alpha_eff  = alpha_target;
    else
        % fiber 没指定损耗，就保持原样（alpha_in 仅用于 debug）
        D_op_fixed = D_op;
        alpha_eff  = alpha_in;
    end

    alpha_dBkm = alpha_eff * 4.343 * 1e3;
end
