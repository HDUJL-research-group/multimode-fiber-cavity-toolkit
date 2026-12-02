function [A_out, T_delay_out] = SteppingCaller_no_adaptive( ...
    sim, ...
    num_zPoints, save_points, num_zPoints_persave, ...
    initial_condition, ...
    prefactor, ...
    SRa_info, SRb_info, SK_info, ...
    omegas, D, ...
    haw, hbw, ...
    haw_sponRS, hbw_sponRS, sponRS_prefactor)

% --- 最小版非自适应被动步进器（固定步长SSFM，标量多模，无Raman/增益） ---
% 约定：D 为 RK4IP 情形下的 D_op*Δz/2（你的上游就是这样设置的）
%      若传入的是 MPA 的 D 结构体，这里直接报错（最小版不支持）

Nt = size(initial_condition.fields,1);
M  = size(initial_condition.fields,2);
dt = initial_condition.dt; %#ok<NASGU>

if isstruct(D)
    error('SteppingCaller_no_adaptive:NotSupported', ...
          '最小版步进器仅支持 RK4IP 预处理（D 为数值矩阵）; MPA 结构体 D 暂不支持。');
end

% 固定步长
dz = gather_if_gpu(sim.deltaZ);
if isempty(dz) || ~isfinite(dz) || dz<=0
    error('SteppingCaller_no_adaptive:BadStep','sim.deltaZ 无效。');
end

% 预分配输出：保存点数量由上游传入
A_out        = zeros(Nt, M, save_points, 'like', initial_condition.fields);
T_delay_out  = zeros(save_points,1,'like',dz);

% 初场：上游的约定是 time-domain -> 在 adaptive 里会 ifft 转到频域
% 这里保持一致：频域变量记为 a（与自适应版一致），非线性在时域做
a = ifft(initial_condition.fields);

% 线性半步传播算子（频域）
Lh = exp(D);    % D = D_op * dz/2

% 非线性系数：prefactor = 1i*n2*(omega+2πf0)/c（频域向量）
% 在时域做非线性，取中心频率近似一个常数（常见做法）
if isvector(prefactor)
    gamma0 = prefactor(round(end/2));
else
    gamma0 = 1i*1e-20; % 极端兜底，不应触发
end

% 取 Kerr 四阶张量（大小 MxMxMxM）
% 注意：上游 calc_SRSK 给出的通常不是完整 4D 张量，而是稀疏索引表示。
% 这里优先使用 SK_info（它更接近实际 Kerr 系数），必要时再回退到 SRa/SRb。
SR = get_Kerr_tensor(SRa_info, SRb_info, SK_info, M);

% 保存初场（按 GMMNLSE 风格，保存 time-domain）
A_out(:,:,1) = fft(a); % 频->时
T_delay_out(1) = 0;

% 主循环（固定步长）
z = 0;
save_i = 2;   % 第1个保存点是输入
next_save_z = dz * num_zPoints_persave;

% 允许极小的浮点误差
z_end = double((save_points-1) * (dz * num_zPoints_persave));

while z + 1e-15 < z_end
    % 线性半步：频域
    a = a .* Lh;

    % 非线性全步：时域
    u = fft(a);  % 时域 Nt×M

    % 计算每个模式的非线性项 NL(:,j) = sum_{lmn} SR(j,l,m,n) * u_l * u_m * conj(u_n)
    NL = zeros(Nt,M,'like',u);
    for j = 1:M
        acc = zeros(Nt,1,'like',u);
        Sj = reshape(SR(j,:,:,:), [M M M]);
        for l = 1:M
            for m = 1:M
                ul_um = u(:,l).*u(:,m);
                for n = 1:M
                    c4 = Sj(l,m,n);
                    if c4 ~= 0
                        acc = acc + c4 .* ul_um .* conj(u(:,n));
                    end
                end
            end
        end
        NL(:,j) = acc;
    end

    % 非线性相位
    u = u .* exp(gamma0 .* dz .* NL);

    % 回到频域
    a = ifft(u);

    % 线性半步
    a = a .* Lh;

    % 前进
    z = z + dz;

    % 是否到保存点
    if z + 1e-15 >= next_save_z && save_i <= save_points
        A_out(:,:,save_i)   = fft(a);   % 按仓库习惯保存时域
        T_delay_out(save_i) = 0;
        save_i = save_i + 1;
        next_save_z = next_save_z + dz*num_zPoints_persave;
    end
end

end

% ---------- helpers ----------
function y = gather_if_gpu(x)
    if isa(x,'gpuArray'), y = gather(x); else, y = x; end
end

function SR = get_Kerr_tensor(SRa_info, SRb_info, SK_info, M)
    % 1) 优先直接取完整 4D 张量
    SR = try_get_full_tensor(SK_info, M);
    if isempty(SR), SR = try_get_full_tensor(SRa_info, M); end
    if isempty(SR), SR = try_get_full_tensor(SRb_info, M); end
    if ~isempty(SR), return; end

    % 2) 优先从 SK_info 的稀疏表示恢复
    SR = try_rebuild_sparse_tensor(SK_info, {'SK','S','SR'}, M);
    if isempty(SR)
        SR = try_rebuild_sparse_tensor(SRa_info, {'SRa','S','SR'}, M);
    end
    if isempty(SR)
        SR = try_rebuild_sparse_tensor(SRb_info, {'SRb','S','SR'}, M);
    end

    if isempty(SR)
        error('SteppingCaller_no_adaptive:NoSR', ...
            '无法从 SK_info/SRa_info/SRb_info 中恢复 Kerr 四阶张量。');
    end
end

function SR = try_get_full_tensor(Sinfo, M)
    SR = [];
    if ~isstruct(Sinfo), return; end
    try_names = {'SR','S','S_tensor','S_tensors'};
    for k = 1:numel(try_names)
        nm = try_names{k};
        if isfield(Sinfo,nm)
            cand = gather_if_gpu(Sinfo.(nm));
            if isnumeric(cand) && ndims(cand) >= 4 ...
                    && size(cand,1) >= M && size(cand,2) >= M ...
                    && size(cand,3) >= M && size(cand,4) >= M
                SR = cand(1:M,1:M,1:M,1:M);
                return;
            end
        end
    end
end

function SR = try_rebuild_sparse_tensor(Sinfo, coef_names, M)
    SR = [];
    if ~isstruct(Sinfo) || ~isfield(Sinfo,'nonzero_midx1234s')
        return;
    end

    coef = [];
    for k = 1:numel(coef_names)
        nm = coef_names{k};
        if isfield(Sinfo, nm)
            coef = gather_if_gpu(Sinfo.(nm));
            if ~isempty(coef)
                break;
            end
        end
    end
    if isempty(coef), return; end

    idx = double(gather_if_gpu(Sinfo.nonzero_midx1234s));
    if size(idx,1) ~= 4
        error('SteppingCaller_no_adaptive:BadSparseS', ...
            'nonzero_midx1234s 尺寸非法，应为 4×Q。');
    end

    coef = coef(:);
    Q = min(size(idx,2), numel(coef));
    SR = zeros(M,M,M,M);

    for q = 1:Q
        j = idx(1,q); k = idx(2,q); l = idx(3,q); m = idx(4,q);
        if j>=1 && j<=M && k>=1 && k<=M && l>=1 && l<=M && m>=1 && m<=M
            SR(j,k,l,m) = SR(j,k,l,m) + coef(q);
        end
    end
end
