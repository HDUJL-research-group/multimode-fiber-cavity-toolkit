function [A1, dummy_a5_1, opt_deltaZ, success] = stepping_MPA_nogain_adaptive( ...
    A0, dummy_dt, ...
    sim, prefactor, ...
    SRa_info, SRb_info, SK_info, ...
    D_op, ...
    haw, hbw, ...
    haw_sponRS, hbw_sponRS, sponRS_prefactor, ...
    dummy_a5_1, ...
    dummy_G, dummy_saturation)
%STEPPING_MPA_NOGAIN_ADAPTIVE  Take one MPA step (no gain)
% 主要优化：
% 1) Kerr 非线性优先使用 sim.NLmap 的 X*C 矩阵乘法（Nt×Q * Q×Nm）→ 大幅提速
% 2) 线性算子只计算一次 Lpos=exp(D*Δz_sub)，各子步用 cumprod 构造 exp(D*z)
% 3) 降低分配：按需分配、复用变量；避免不必要的 clear/permute
%
% 需要 sim.NLmap 含字段：k,l,m (Q×1), C (Q×Nmodes 稀疏/稠密)
% 若 sim.gpu_yes，则自动把 C 转成 gpuArray(full(C))（Q 通常不大）

% ---------- 基础量 ----------
Msub     = sim.MPA.M;                       % MPA 子步数
small_dZ = sim.deltaZ / Msub;               % 子步长
[N, num_modes] = size(A0);
anisotropic_Raman_included = ~sim.scalar && sim.Raman_model==2;
exact_ordered_scalar_overlap = ...
    isfield(sim,'exact_ordered_scalar_overlap') && ...
    ~isempty(sim.exact_ordered_scalar_overlap) && ...
    logical(sim.exact_ordered_scalar_overlap);

% 入口场确保复数
if isreal(A0), A0 = complex(A0); end

% ---------- 线性算子：exp(D* z) 用一次 exp + cumprod ----------
% 兼容旧式传入（struct）与矩阵传入（N×Nm）
if isstruct(D_op) && isfield(D_op,'pos') && isfield(D_op,'neg')
    D = D_op;   % 已预构造好的指数
else
    % 仅计算一次 Lpos，然后沿子步维度 cumprod
    Lpos = exp(D_op .* small_dZ);               % (N×Nm)
    if sim.gpu_yes && ~isa(Lpos,'gpuArray'), Lpos = gpuArray(Lpos); end
    oneN = ones(N, num_modes, 'like', A0);
    D.pos = cat(3, oneN, cumprod(repmat(Lpos,1,1,Msub), 3));   % (N×Nm×(M+1))
    D.neg = 1 ./ D.pos;
end

% ---------- 自发拉曼 ----------
if sim.include_sponRS
    if sim.gpu_yes
        Ra_sponRS = complex(zeros(N, Msub+1, num_modes, num_modes, 'gpuArray'));
        Rb_sponRS = complex(zeros(N, Msub+1, num_modes, num_modes, 'gpuArray'));
        A_sponRS  = fft( sponRS_prefactor{1} .* ...
                         sqrt(abs(randn(N,Msub+1,num_modes,'gpuArray'))) ...
                         .* exp(1i*2*pi*rand(N,Msub+1,num_modes,'gpuArray')) , [], 1 );
    else
        Ra_sponRS = complex(zeros(N, Msub+1, num_modes, num_modes));
        Rb_sponRS = complex(zeros(N, Msub+1, num_modes, num_modes));
        A_sponRS  = fft( sponRS_prefactor{1} .* ...
                         sqrt(abs(randn(N,Msub+1,num_modes))) ...
                         .* exp(1i*2*pi*rand(N,Msub+1,num_modes)) , [], 1 );
    end
else
    Ra_sponRS = [];
    Rb_sponRS = [];
    A_sponRS  = [];
end

% ---------- 初始化 ψ ----------
psi = repmat(A0, 1, 1, Msub+1);                 % 频域 ψ(w,z)
current_psi_half_parallelization = psi(:,:,Msub+1);

% ---------- Kerr 计算路径选择 ----------
has_NLmap = isfield(sim,'NLmap') && ~isempty(sim.NLmap) ...
            && isfield(sim.NLmap,'k') && isfield(sim.NLmap,'l') ...
            && isfield(sim.NLmap,'m') && isfield(sim.NLmap,'C');
strict_chunked_NLmap = false;
if isfield(sim,'kerr_nlmap_route') && ~isempty(sim.kerr_nlmap_route)
    nlmap_route = lower(char(string(sim.kerr_nlmap_route)));
    if ~strcmp(nlmap_route,'strict_chunked_v1')
        error('stepping_MPA_nogain_adaptive:UnknownKerrNLmapRoute', ...
            'Unsupported kerr_nlmap_route "%s".',nlmap_route);
    end
    if ~has_NLmap || ~isfield(sim.NLmap,'schema') || ...
            ~strcmp(sim.NLmap.schema,'mmtools_kerr_nlmap_v1') || ...
            ~isfield(sim,'kerr_nlmap_scope') || ...
            ~strcmp(char(string(sim.kerr_nlmap_scope)),'passive_tmf') || ...
            ~sim.scalar || sim.gain_model~=0
        error('stepping_MPA_nogain_adaptive:InvalidStrictKerrNLmap', ...
            ['strict_chunked_v1 requires the validated scalar ' ...
             'passive-TMF NLmap.']);
    end
    strict_chunked_NLmap = true;
end
use_NLmap = has_NLmap;
if exact_ordered_scalar_overlap && ...
        (~strict_chunked_NLmap || ~sim.scalar || ...
         ~ismember(num_modes,[2 3]) || ...
         sim.gain_model~=0 || sim.include_sponRS)
    error('stepping_MPA_nogain_adaptive:InvalidOrderedOverlapRoute', ...
        ['exact_ordered_scalar_overlap is restricted to the two-/three-mode ' ...
         'scalar passive-TMF strict_chunked_v1 route without passive ' ...
         'spontaneous Raman.']);
end

if sim.gpu_yes && use_NLmap
    % 准备 GPU 上的 C
    if issparse(sim.NLmap.C)
        Cmap = gpuArray(full(sim.NLmap.C));
    else
        Cmap = gpuArray(sim.NLmap.C);
    end
else
    % CPU 情况或没有 GPU
    if use_NLmap
        Cmap = sim.NLmap.C;
    else
        Cmap = [];
    end
end


% ====================== 迭代求解 ======================
for n_it = 1:sim.MPA.n_tot_max

    % A(w,z) = exp(Dz) .* ψ(w,z)   ->  A_t = fft(A_w)
    % 这里的 permute 与原版保持一致（N, M+1, Nm）
    A_w = permute(D.pos .* psi, [1 3 2]);
    A_t = fft(A_w, [], 1);

    % -------- 计算 Kerr（优先用 NLmap） --------
    if strict_chunked_NLmap
        % One/few unique (k,l,m) products at a time: avoids the legacy
        % Kerr4(N,Mz,Nm,Nm) allocation while retaining double precision.
        chunk_terms = 1;
        if isfield(sim,'kerr_nlmap_chunk_terms') && ...
                ~isempty(sim.kerr_nlmap_chunk_terms)
            chunk_terms = double(sim.kerr_nlmap_chunk_terms);
        end
        if ~isscalar(chunk_terms) || ~isfinite(chunk_terms) || ...
                chunk_terms<1 || chunk_terms~=round(chunk_terms)
            error('stepping_MPA_nogain_adaptive:InvalidNLmapChunkSize', ...
                'kerr_nlmap_chunk_terms must be a positive integer.');
        end
        Kerr = compute_kerr_via_NLmap_chunked_strict( ...
            A_t,sim.NLmap.k,sim.NLmap.l,sim.NLmap.m,Cmap,chunk_terms);
    elseif use_NLmap
        % Kerr 直接得到 (N, M+1, Nm)
        Kerr = compute_kerr_via_NLmap(A_t, sim.NLmap.k, sim.NLmap.l, sim.NLmap.m, Cmap, sim.gpu_yes);
    else
        % 回退路径（兼容原有实现）——GPU 走 CUDA 核，CPU 走原循环
        if sim.gpu_yes
            % 这里使用原 CUDA 核接口；随后在 4 维上求和到 3 维
            Kerr4 = complex(zeros(N, Msub+1, num_modes, num_modes, 'gpuArray'));
            if sim.scalar
                % 标量时 CUDA 核输出存入 Kerr4 的最后一维，然后求和
                [Kerr4, ~] = feval(sim.cuda_SRSK, ...
                                   Kerr4, complex(zeros(N,Msub+1,num_modes,'gpuArray')), ...
                                   complex(A_t), ...
                                   SK_info.SK, SRa_info.SRa, ...
                                   SRa_info.nonzero_midx1234s, ...
                                   SRa_info.beginning_nonzero, SRa_info.ending_nonzero, ...
                                   false, ...          % 不计算 Raman
                                   int32(N), Msub+1, num_modes, ...
                                   sim.cuda_num_operations_SRSK);
            else
                [Kerr4, ~, ~] = feval(sim.cuda_SRSK, ...
                                   Kerr4, complex(zeros(N,Msub+1,num_modes,num_modes,'gpuArray')), complex(zeros(N,Msub+1,num_modes,num_modes,'gpuArray')), ...
                                   complex(A_t), ...
                                   SK_info.SK,   SK_info.nonzero_midx1234s,  SK_info.beginning_nonzero,  SK_info.ending_nonzero, ...
                                   SRa_info.SRa, SRa_info.nonzero_midx1234s, SRa_info.beginning_nonzero, SRa_info.ending_nonzero, ...
                                   SRb_info.SRb, SRb_info.nonzero_midx1234s, SRb_info.beginning_nonzero, SRb_info.ending_nonzero, ...
                                   false, false, ...
                                   N, Msub+1, num_modes, ...
                                   sim.cuda_num_operations_SRSK);
            end
            Kerr = sum(Kerr4,4);  % -> (N, M+1, Nm)
        else
            % CPU 原循环（保持你原先逻辑）
            Kerr = complex(zeros(N, Msub+1, num_modes));
            for j = 1:num_modes
                nz = find(SK_info.nonzero_midx1234s(1,:)==j);
                k = SK_info.nonzero_midx1234s(2,nz);
                l = SK_info.nonzero_midx1234s(3,nz);
                m = SK_info.nonzero_midx1234s(4,nz);
                Kerr(:,:,j) = sum( permute(SK_info.SK(nz),[3 2 1]) .* ...
                                   A_t(:,:,k) .* A_t(:,:,l) .* conj(A_t(:,:,m)), 3);
            end
        end
    end

    % -------- Raman 项（如开启） --------
    if sim.Raman_model ~= 0
        % 预分配 Ra/Rb；按需开启各分量
        if sim.gpu_yes
            Ra = complex(zeros(N, Msub+1, num_modes, num_modes, 'gpuArray'));
            if anisotropic_Raman_included
                Rb = complex(zeros(N, Msub+1, num_modes, num_modes, 'gpuArray'));
            else
                Rb = [];
            end
        else
            Ra = complex(zeros(N, Msub+1, num_modes, num_modes));
            if anisotropic_Raman_included
                Rb = complex(zeros(N, Msub+1, num_modes, num_modes));
            else
                Rb = [];
            end
        end

        % 生成 A_m*conj(A_n) 的所有需要组合（只在 CPU 路径复用你原实现）
        if ~sim.gpu_yes
            if n_it == 1
                midx34s_sub2ind = @(x) cellfun(@(xx) ...
                    feval(@(sub) sub2ind(num_modes*ones(1,2),sub{:}), num2cell(xx)), ...
                    mat2cell(x,2,ones(1,size(x,2))));
                SRa_nonzero_midx34s = midx34s_sub2ind(SRa_info.nonzero_midx34s);
                if anisotropic_Raman_included
                    SRb_nonzero_midx34s = midx34s_sub2ind(SRb_info.nonzero_midx34s);
                end
            end
            Ra_mn = A_t(:, :, SRa_info.nonzero_midx34s(1,:)) .* conj(A_t(:, :, SRa_info.nonzero_midx34s(2,:)));
            if anisotropic_Raman_included
                Rb_mn = A_t(:, :, SRb_info.nonzero_midx34s(1,:)) .* conj(A_t(:, :, SRb_info.nonzero_midx34s(2,:)));
            end
            if sim.include_sponRS
                Ra_mn_sponRS =      A_t(:, :, SRa_info.nonzero_midx34s(1,:)).*conj(A_sponRS(:, :, SRa_info.nonzero_midx34s(2,:))) + ...
                               A_sponRS(:, :, SRa_info.nonzero_midx34s(1,:)).*conj(     A_t(:, :, SRa_info.nonzero_midx34s(2,:))) + ...
                               A_sponRS(:, :, SRa_info.nonzero_midx34s(1,:)).*conj(A_sponRS(:, :, SRa_info.nonzero_midx34s(2,:)));
                if anisotropic_Raman_included
                    Rb_mn_sponRS =      A_t(:, :, SRb_info.nonzero_midx34s(1,:)).*conj(A_sponRS(:, :, SRb_info.nonzero_midx34s(2,:))) + ...
                                   A_sponRS(:, :, SRb_info.nonzero_midx34s(1,:)).*conj(     A_t(:, :, SRb_info.nonzero_midx34s(2,:))) + ...
                                   A_sponRS(:, :, SRb_info.nonzero_midx34s(1,:)).*conj(A_sponRS(:, :, SRb_info.nonzero_midx34s(2,:)));
                end
            end
        end

        % GPU Raman: default uses the established symmetric-pair CUDA
        % kernel; the explicit ordered-overlap diagnostic uses exact terms.
        if sim.gpu_yes && exact_ordered_scalar_overlap
            % The established scalar CUDA kernel assumes an (l,m)-symmetric
            % overlap tensor and doubles every l~=m entry.  That is correct
            % for the physical full tensor but would silently restore an
            % ordered term deleted by a channel-ablation mask.  This small
            % two-mode opt-in contraction preserves every ordered SR entry.
            Ra = compute_ordered_scalar_raman_local( ...
                A_t,SRa_info,num_modes);
        elseif sim.gpu_yes
            if sim.scalar
                % 标量 Raman
                [~, Ra] = feval(sim.cuda_SRSK, ...
                               complex(zeros(N,Msub+1,num_modes,num_modes,'gpuArray')), Ra, ...
                               complex(A_t), ...
                               SK_info.SK, SRa_info.SRa, ...
                               SRa_info.nonzero_midx1234s, ...
                               SRa_info.beginning_nonzero, SRa_info.ending_nonzero, ...
                               true, ...
                               int32(N), Msub+1, num_modes, ...
                               sim.cuda_num_operations_SRSK);
                if sim.include_sponRS
                    Ra_sponRS = feval(sim.cuda_sponRS, ...
                                      Ra_sponRS, ...
                                      complex(A_t), A_sponRS, ...
                                      SRa_info.SRa, ...
                                      SRa_info.nonzero_midx1234s, ...
                                      SRa_info.beginning_nonzero, SRa_info.ending_nonzero, ...
                                      int32(N), Msub+1, num_modes);
                end
            else
                [~, Ra, Rb] = feval(sim.cuda_SRSK, ...
                                   complex(zeros(N,Msub+1,num_modes,num_modes,'gpuArray')), Ra, Rb, ...
                                   complex(A_t), ...
                                   SK_info.SK,   SK_info.nonzero_midx1234s,  SK_info.beginning_nonzero,  SK_info.ending_nonzero, ...
                                   SRa_info.SRa, SRa_info.nonzero_midx1234s, SRa_info.beginning_nonzero, SRa_info.ending_nonzero, ...
                                   SRb_info.SRb, SRb_info.nonzero_midx1234s, SRb_info.beginning_nonzero, SRb_info.ending_nonzero, ...
                                   true, (sim.Raman_model==2), ...
                                   N, Msub+1, num_modes, ...
                                   sim.cuda_num_operations_SRSK);
                if sim.include_sponRS
                    [Ra_sponRS, Rb_sponRS] = feval(sim.cuda_sponRS, ...
                                                   Ra_sponRS, Rb_sponRS, ...
                                                   complex(A_t), A_sponRS, ...
                                                   SRa_info.SRa, SRa_info.nonzero_midx1234s, SRa_info.beginning_nonzero, SRa_info.ending_nonzero, ...
                                                   SRb_info.SRb, SRb_info.nonzero_midx1234s, SRb_info.beginning_nonzero, SRb_info.ending_nonzero, ...
                                                   ~sim.scalar, ...
                                                   int32(N), Msub+1, num_modes, ...
                                                   sim.cuda_num_operations_sponRS);
                end
            end
        else
            % CPU 路径继续用你原来的 Ra/Rb 构造逻辑
            for j = 1:num_modes
                % Ra
                for k2 = 1:num_modes
                    nz1 = find(SRa_info.nonzero_midx1234s(1,:)==j);
                    nz  = nz1( SRa_info.nonzero_midx1234s(2,nz1)==k2 );
                    m3  = SRa_info.nonzero_midx1234s(3,nz);
                    n4  = SRa_info.nonzero_midx1234s(4,nz);
                    % 把 (m,n) 映射到 Ra_mn 的索引
                    idx = arrayfun(@(i) find(SRa_nonzero_midx34s==i,1), ...
                           sub2ind([num_modes num_modes],double(m3),double(n4)) );
                    Ra(:,:,j,k2) = sum( permute(SRa_info.SRa(nz),[3 2 1]) .* Ra_mn(:,:,idx), 3);
                    if sim.include_sponRS
                        Ra_sponRS(:,:,j,k2) = sum(permute(SRa_info.SRa(nz),[3 2 1]) .* Ra_mn_sponRS(:,:,idx),3);
                    end
                end
                % Rb（各向异性时）
                if anisotropic_Raman_included
                    for k2 = 1:num_modes
                        nz1 = find(SRb_info.nonzero_midx1234s(1,:)==j);
                        nz  = nz1( SRb_info.nonzero_midx1234s(2,nz1)==k2 );
                        m3  = SRb_info.nonzero_midx1234s(3,nz);
                        n4  = SRb_info.nonzero_midx1234s(4,nz);
                        idx = arrayfun(@(i) find(SRb_nonzero_midx34s==i,1), ...
                               sub2ind([num_modes num_modes],double(m3),double(n4)) );
                        Rb(:,:,j,k2) = sum( permute(SRb_info.SRb(nz),[3 2 1]) .* Rb_mn(:,:,idx), 3);
                        if sim.include_sponRS
                            Rb_sponRS(:,:,j,k2) = sum(permute(SRb_info.SRb(nz),[3 2 1]) .* Rb_mn_sponRS(:,:,idx),3);
                        end
                    end
                end
            end
        end

        % -------- 频域卷积并与 A_t 乘、合并 --------
        Ra = fft(haw .* ifft(Ra, [], 1), [], 1);
        if sim.include_sponRS
            Ra_sponRS = fft(haw_sponRS .* ifft(Ra_sponRS, [], 1) .* sponRS_prefactor{2}, [], 1);
        end
        if anisotropic_Raman_included
            Rb = fft(hbw .* ifft(Rb, [], 1), [], 1);
            if sim.include_sponRS
                Rb_sponRS = fft(hbw_sponRS .* ifft(Rb_sponRS, [], 1) .* sponRS_prefactor{2}, [], 1);
            end
        end

        if ~anisotropic_Raman_included
            if sim.include_sponRS
                nonlinear = Kerr + sum( (Ra+Ra_sponRS) .* permute(A_t,[1 2 4 3]), 4);
            else
                nonlinear = Kerr + sum( Ra .* permute(A_t,[1 2 4 3]), 4);
            end
        else
            if sim.include_sponRS
                nonlinear = Kerr + sum( (Ra+Rb+Ra_sponRS+Rb_sponRS) .* permute(A_t,[1 2 4 3]), 4);
            else
                nonlinear = Kerr + sum( (Ra+Rb) .* permute(A_t,[1 2 4 3]), 4);
            end
        end

    else
        % 无 Raman：非线性项就是 Kerr
        nonlinear = Kerr;    % (N, M+1, Nm)
    end

    % ---------- 乘非线性系数并回到频域 ----------
    % 这里 nonlinear 当前在“时域”，ifft -> 频域
    nonlinear = prefactor .* ifft(nonlinear, [], 1);    % (N,M+1,Nm) in freq
    nonlinear = permute(nonlinear,[1,3,2]);             % -> (N,Nm,M+1)
    nonlinear = small_dZ .* D.neg .* nonlinear;         % 被积项

    % ---------- Adams-Moulton 更新 ψ ----------
    last_psi_half_parallelization = current_psi_half_parallelization;

    if sim.gpu_yes
        psi = feval(sim.cuda_MPA_psi_update, psi, nonlinear, sim.MPA.coeff, ...
                    N, Msub+1, num_modes);
    else
        for Midx = 1:Msub
            psi(:,:,Midx+1) = psi(:,:,1) + sum(nonlinear(:,:,1:Midx+1) .* sim.MPA.coeff(Midx,:,1:Midx+1), 3);
        end
    end

    % ---------- 收敛性判据 ----------
    current_psi_half_parallelization = ...
        psi(:,:,1) + 2*sum(nonlinear(:,:,1:2:end) .* sim.MPA.coeff(Msub/2,:,1:Msub/2+1), 3);

    energy_current = sum(abs(current_psi_half_parallelization).^2);
    weight  = energy_current / sum(energy_current);
    NRMSE_p = sqrt(sum(abs(current_psi_half_parallelization - last_psi_half_parallelization).^2) ...
                   ./ energy_current) .* weight;
    NRMSE_p(isnan(NRMSE_p)) = 0;
    avg_NRMSE = sum(NRMSE_p);

    if avg_NRMSE < sim.MPA.tol && n_it >= sim.MPA.n_tot_min
        break;
    end
    if n_it == sim.MPA.n_tot_max
        error('Error in GMMNLSE_MPA_step: The step did not converge after %d iterations, aborting.', sim.MPA.n_tot_max);
    end
end

% ---------- 输出 ----------
psi_full = psi(:,:,Msub+1);
A1 = D.pos(:,:,Msub+1) .* psi_full;

% 步长自适应
err = sqrt(sum(abs(current_psi_half_parallelization-psi_full).^2) ./ energy_current) .* weight;
err(isnan(err)) = 0;
err = sum(err);

if isnan(err)
    opt_deltaZ = 0.5 * sim.deltaZ;
    success    = false;
else
    opt_deltaZ = max(0.5, min(2, 0.8 * (sim.adaptive_deltaZ.threshold/err)^(1/3))) * sim.deltaZ;
    success    = (err < sim.adaptive_deltaZ.threshold);
end
end

% ====================== 局部函数 ======================
function Kerr = compute_kerr_via_NLmap(A_t, k, l, m, Cmap, useGPU)
% A_t: (N, M+1, Nm)  —— 时域场
% 生成 X(:,q)=A_k*A_l*conj(A_m)，再一次性 NL = X*C
N  = size(A_t,1);
Mz = size(A_t,2);
Nm = size(A_t,3);
Q  = numel(k);

Kerr = complex(zeros(N, Mz, Nm, 'like', A_t));
% 分 z-切片做，内存更友好
for z = 1:Mz
    Ap = A_t(:,z,:);                     % (N×1×Nm)
    Ap = reshape(Ap, N, Nm);             % (N×Nm)
    Xk = Ap(:, k);
    Xl = Ap(:, l);
    Xm = Ap(:, m);
    X  = Xk .* Xl .* conj(Xm);           % (N×Q)
    if useGPU, X = gpuArray(X); end
    Kerr(:,z,:) = reshape( X * Cmap, [N,1,Nm] );
end
end

function Kerr = compute_kerr_via_NLmap_chunked_strict( ...
        A_t,k,l,m,Cmap,chunk_terms)
% Algebraically identical to sum_q A_k A_l conj(A_m) C(q,j), but bounded
% to N-by-chunk_terms scratch arrays.  calc_SRSK has already folded the
% CUDA symmetric-pair ordered triples into C for GPU runs.
N=size(A_t,1);
Mz=size(A_t,2);
Nm=size(A_t,3);
Q=numel(k);
k=double(k(:));
l=double(l(:));
m=double(m(:));
Kerr=complex(zeros(N,Mz,Nm,'like',A_t));
for z=1:Mz
    Ap=reshape(A_t(:,z,:),N,Nm);
    Kslice=complex(zeros(N,Nm,'like',A_t));
    for q0=1:chunk_terms:Q
        qidx=q0:min(q0+chunk_terms-1,Q);
        X=Ap(:,k(qidx)).*Ap(:,l(qidx)).*conj(Ap(:,m(qidx)));
        Kslice=Kslice+X*Cmap(qidx,:);
    end
    Kerr(:,z,:)=reshape(Kslice,N,1,Nm);
end
end

function Ra=compute_ordered_scalar_raman_local(A_t,SRa_info,num_modes)
% Exact ordered SR contraction for the opt-in two-mode scalar GPU route.
% Ra(:,:,j,k)=sum_lm SR(j,k,l,m)*A_l*conj(A_m).  The subsequent common
% Raman convolution and multiplication by A_k remain in the main stepper.
idx=double(gather(SRa_info.nonzero_midx1234s));
coeff=SRa_info.SRa;
N=size(A_t,1);
Mz=size(A_t,2);
Ra=complex(zeros(N,Mz,num_modes,num_modes,'like',A_t));
for j=1:num_modes
    for k=1:num_modes
        nz=find(idx(1,:)==j & idx(2,:)==k);
        if isempty(nz),continue;end
        acc=complex(zeros(N,Mz,'like',A_t));
        for q=reshape(nz,1,[])
            acc=acc+coeff(q).*A_t(:,:,idx(3,q)).* ...
                conj(A_t(:,:,idx(4,q)));
        end
        Ra(:,:,j,k)=acc;
    end
end
end
