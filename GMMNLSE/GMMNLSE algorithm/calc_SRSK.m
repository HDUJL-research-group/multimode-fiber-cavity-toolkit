function [SK_info, SRa_info, SRb_info] = calc_SRSK(fiber,sim,num_spatial_modes)
%CALC_SRSK It computes the SR and SK values required for the GMMNLSE
% 额外优化：
% - 支持 sim.S_threshold （相对最大值阈值）对 SR/SK 稀疏化，显著降低后续复杂度
% - 构建 Kerr 非线性矩阵乘映射 NLmap：将 sum_{k,l,m} S_{jklm} A_k A_l A_m^* 改写为 X*C
%   NLmap 存放于 SK_info.NLmap（主脚本可赋给 sim.NLmap 以供步进器使用）

% Exact ordered overlaps are an opt-in diagnostic route.  The established
% GPU ABI assumes S(j,k,l,m)=S(j,k,m,l), stores one member of each (l,m)
% pair, and restores the other member analytically.  A channel-ablation
% tensor is deliberately not symmetric in (l,m), so that compression would
% silently restore a deleted term.  Preserve every ordered entry only when
% this explicit flag is true; all default/false behavior is unchanged.
exact_ordered_scalar_overlap = isfield(sim,'exact_ordered_scalar_overlap') && ...
    ~isempty(sim.exact_ordered_scalar_overlap) && ...
    logical(sim.exact_ordered_scalar_overlap);
if exact_ordered_scalar_overlap && ~sim.scalar
    error('calc_SRSK:OrderedOverlapScalarOnly', ...
        'exact_ordered_scalar_overlap currently supports scalar fields only.');
end
compress_gpu_pairs = logical(sim.gpu_yes) && ~exact_ordered_scalar_overlap;

% ---------------- SRa（从 fiber.SR 提取非零） ----------------
nonzero_midx1234s = find(permute(fiber.SR,[4 3 2 1])); % 在 SR 上找非零
nonzero_midx1234s = reverse_linear_indexing(nonzero_midx1234s,num_spatial_modes);
[midx1,midx2,midx3,midx4] = ind2sub(num_spatial_modes*ones(1,4),nonzero_midx1234s'); % -> 下标
SRa_info.nonzero_midx1234s = uint8([midx1;midx2;midx3;midx4]);
SRa_info.SRa = fiber.SR(nonzero_midx1234s); % 对应系数
clear nonzero_midx1234s midx1 midx2

% ---- 先在 CPU 侧计算 Raman 用的 (m,n) 配对（仅 CPU 分支需要） ----
if sim.gpu_yes
   % GPU 情况下这里无需 nonzero_midx34s
else
    tmp = cellfun(@(SR12) any(SR12(:)), ...
          mat2cell(fiber.SR,num_spatial_modes,num_spatial_modes,ones(num_spatial_modes,1),ones(num_spatial_modes,1)));
    nonzero_midx34s = find(squeeze(tmp));
    [midx3,midx4] = ind2sub(num_spatial_modes*ones(1,2),nonzero_midx34s');
    SRa_info.nonzero_midx34s = uint8([midx3;midx4]);
end
clear midx3 midx4

% ---------------- 可选：对 SRa 做阈值稀疏化（先砍一轮） ----------------
if isfield(sim,'S_threshold') && ~isempty(sim.S_threshold) && sim.S_threshold>0
    thr = sim.S_threshold * max(abs(SRa_info.SRa));
    keep = abs(SRa_info.SRa) >= thr;
    SRa_info.SRa = SRa_info.SRa(keep);
    SRa_info.nonzero_midx1234s = SRa_info.nonzero_midx1234s(:, keep);
    if ~sim.gpu_yes && isfield(SRa_info,'nonzero_midx34s')
        % nonzero_midx34s 只是 (m,n) 组合列表，阈值不会破坏它的使用
    end
end

% ---------------- 生成 SK / SRb ----------------
if sim.scalar
    [SRa_info.nonzero_midx1234s,SRa_info.SRa,...
     SRa_info.beginning_nonzero,SRa_info.ending_nonzero] = refine_scalar_S( ...
        SRa_info.nonzero_midx1234s, SRa_info.SRa, ...
        num_spatial_modes, compress_gpu_pairs);

    % 标量偏振因子
    switch sim.ellipticity
        case 0, SK_factor = 1;      % 线偏振
        case 1, SK_factor = 2/3;    % 圆偏振
        otherwise
            error('calc_SRSK:ellipticityError',...
                'The scalar mode supports only linear and circular polarizations.');
    end
    SK_info = struct('SK',SK_factor*SRa_info.SRa,...
                     'nonzero_midx1234s', SRa_info.nonzero_midx1234s,...
                     'beginning_nonzero',SRa_info.beginning_nonzero,...
                     'ending_nonzero',SRa_info.ending_nonzero);
    SRb_info = []; % dummy
else
    [SK_info, SRa_info, SRb_info] = calc_polarized_SRSK( ...
        SRa_info, sim.ellipticity, num_spatial_modes*2, sim.Raman_model==2, sim.gpu_yes);
end

% ---------------- (1-fr) 并入 SK，避免运行时重复乘 ----------------
if sim.Raman_model ~= 0
    SK_info.SK = (1-fiber.fr) * SK_info.SK;
end

% ---------------- 第二次阈值稀疏化：对 SK/SRb 系数 ----------------
if isfield(sim,'S_threshold') && ~isempty(sim.S_threshold) && sim.S_threshold>0
    % —— SK —— 
    if ~isempty(SK_info.SK)
        thr_k = sim.S_threshold * max(abs(SK_info.SK));
        keepk = abs(SK_info.SK) >= thr_k;
        SK_info.SK = SK_info.SK(keepk);
        SK_info.nonzero_midx1234s = SK_info.nonzero_midx1234s(:, keepk);
        % 重新计算 begin/end（给 CUDA 用）
        [SK_info.beginning_nonzero, SK_info.ending_nonzero] = ...
            beginning_idx(SK_info.nonzero_midx1234s, size_unique_modes(SK_info.nonzero_midx1234s));
        SK_info.beginning_nonzero = uint32(SK_info.beginning_nonzero);
        SK_info.ending_nonzero    = uint32(SK_info.ending_nonzero);
    end
    % —— SRb（若存在）——
    if ~isempty(SRb_info)
        thr_b = sim.S_threshold * max(abs(SRb_info.SRb));
        keepb = abs(SRb_info.SRb) >= thr_b;
        SRb_info.SRb = SRb_info.SRb(keepb);
        SRb_info.nonzero_midx1234s = SRb_info.nonzero_midx1234s(:, keepb);
        [SRb_info.beginning_nonzero, SRb_info.ending_nonzero] = ...
            beginning_idx(SRb_info.nonzero_midx1234s, size_unique_modes(SRb_info.nonzero_midx1234s));
        SRb_info.beginning_nonzero = uint32(SRb_info.beginning_nonzero);
        SRb_info.ending_nonzero    = uint32(SRb_info.ending_nonzero);
    end
end

% ---------------- 构建 Kerr 的矩阵乘映射 NLmap（给步进器用） ----------------
% GPU SRSK kernels store only one member of a symmetric (l,m) pair and
% restore the omitted member analytically.  Expand the swapped ordered
% triple in the CPU-resident map; multiplying one complex product by two
% would be wrong because A_l*conj(A_m) is generally complex.
expected_num_modes = num_spatial_modes;
if ~sim.scalar
    expected_num_modes = 2*num_spatial_modes;
end
SK_info.NLmap = build_NLmap_from_SK( ...
    SK_info,sim,expected_num_modes,compress_gpu_pairs, ...
    exact_ordered_scalar_overlap);

% ---------------- CUDA 兼容：把三套结构体搬到 GPU（如需要） ----------------
if sim.gpu_yes
    SK_info = struct('SK',gpuArray(SK_info.SK),...
                     'nonzero_midx1234s', gpuArray(SK_info.nonzero_midx1234s),...
                     'beginning_nonzero', gpuArray(SK_info.beginning_nonzero),...
                     'ending_nonzero', gpuArray(SK_info.ending_nonzero), ...
                     'NLmap', SK_info.NLmap);   % NLmap 保持 CPU（步进器会按需搬 GPU）

    SRa_info = struct('SRa',gpuArray(SRa_info.SRa),...
                      'nonzero_midx1234s', gpuArray(SRa_info.nonzero_midx1234s),...
                      'beginning_nonzero', gpuArray(SRa_info.beginning_nonzero),...
                      'ending_nonzero', gpuArray(SRa_info.ending_nonzero));
    if ~isempty(SRb_info)
        SRb_info = struct('SRb',gpuArray(SRb_info.SRb),...
                          'nonzero_midx1234s', gpuArray(SRb_info.nonzero_midx1234s),...
                          'beginning_nonzero', gpuArray(SRb_info.beginning_nonzero),...
                          'ending_nonzero', gpuArray(SRb_info.ending_nonzero));
    else
        SRb_info = struct('SRb',gpuArray(0),...
                          'nonzero_midx1234s', gpuArray(uint8(zeros(4,1))),...
                          'beginning_nonzero', gpuArray(uint32(0)),...
                          'ending_nonzero', gpuArray(uint32(0)));
    end
else
    % 非 GPU 情况也需要 dummy SRb_info
    if isempty(SRb_info)
        SRb_info = struct('SRb',0,...
                          'nonzero_midx1234s', uint8(zeros(4,1)),...
                          'beginning_nonzero', uint32(0),...
                          'ending_nonzero', uint32(0));
    end
end

end

%% ====== NLmap 构建：把 SK 的 (j,k,l,m,coef) 聚合为 (k,l,m)->行，按 j 入列 ======
function NLmap = build_NLmap_from_SK(SK_info,sim,expected_num_modes, ...
        gpu_pair_compression,ordered_terms_preserved)
% 输入：
%   SK_info.nonzero_midx1234s: 4×Qfull（行分别为 j,k,l,m）
%   SK_info.SK:                Qfull×1
% 输出：
%   NLmap.k, .l, .m : Q×1 的三元组（唯一化后的 (k,l,m)）
%   NLmap.C         : Q×Nm 的稀疏矩阵，每行对应一个 (k,l,m)，每列 j
% 注：保留在 CPU；步进器内部会在需要时转成 gpuArray(full(C))

idx = double(SK_info.nonzero_midx1234s);  % 1-based
coef = double(SK_info.SK(:));
source_nnz = numel(coef);
if isempty(coef)
    NLmap = struct( ...
        'schema','mmtools_kerr_nlmap_v1', ...
        'k',uint16([]),'l',uint16([]),'m',uint16([]), ...
        'C',sparse([],[],[],0,expected_num_modes), ...
        'num_modes',uint32(expected_num_modes), ...
        'source_nnz',uint32(0), ...
        'gpu_pair_compression',gpu_pair_compression, ...
        'cuda_pair_expansion_applied',gpu_pair_compression, ...
        'ordered_terms_preserved',ordered_terms_preserved);
    return;
end
j = idx(1,:).'; k = idx(2,:).'; l = idx(3,:).'; m = idx(4,:).';

Nm = expected_num_modes;
if any(idx(:)<1) || any(idx(:)>Nm)
    error('calc_SRSK:InvalidNLmapIndex', ...
        'Kerr-map indices must lie in [1,%d].',Nm);
end

% refine_scalar_S/refine_polarized_S compress symmetric pairs only for the
% GPU ABI.  Recreate the omitted ordered triple used by the corresponding
% CUDA kernels: scalar: every off-diagonal (l,m) pair; polarized: only
% equal-polarization pairs (one-based parity equality is identical to
% zero-based parity equality).
if gpu_pair_compression
    if sim.scalar
        duplicated_pair = (l~=m);
    else
        duplicated_pair = (l~=m) & (mod(l,2)==mod(m,2));
    end
    j = [j;j(duplicated_pair)];
    k = [k;k(duplicated_pair)];
    l_old = l;
    m_old = m;
    l = [l_old;m_old(duplicated_pair)];
    m = [m_old;l_old(duplicated_pair)];
    coef = [coef;coef(duplicated_pair)];
end

% 1) 先对 (k,l,m) 去重，得到 Q 个三元组
klm = [k l m];
[uniq_klm, ~, qid] = unique(klm, 'rows', 'stable');   % qid: 每条属于第几个三元组
Q = size(uniq_klm,1);

% 2) 聚合到稀疏矩阵：行= qid，列= j，值=coef 累加
C = sparse(qid, j, coef, Q, Nm);

% 写回
NLmap.k = uint16(uniq_klm(:,1));
NLmap.l = uint16(uniq_klm(:,2));
NLmap.m = uint16(uniq_klm(:,3));
NLmap.C = C;
NLmap.schema = 'mmtools_kerr_nlmap_v1';
NLmap.num_modes = uint32(Nm);
NLmap.source_nnz = uint32(source_nnz);
NLmap.gpu_pair_compression = gpu_pair_compression;
NLmap.cuda_pair_expansion_applied = gpu_pair_compression;
NLmap.ordered_terms_preserved = ordered_terms_preserved;
end

%% Helper function
function [SK_info, SRa_info, SRb_info] = calc_polarized_SRSK(mode_info,ellipticity,num_modes,include_anisotropic_Raman,use_gpu)
% —— 保持你原有实现（未改动核心推导），仅函数体略有整理 —— 
sSRa = size(mode_info.SRa);

if sSRa(2) ~= 1
    mode_info.SRa = mode_info.SRa.'; % SR needs to be a column vector
end
if sSRa(1) == 1 && sSRa(2) == 1
    single_mode = true;
else
    single_mode = false;
end

oddidx = @(x) 2*x-1;
evenidx = @(x) 2*x;

%% SRa: isotropic Raman term
odd12 = oddidx(mode_info.nonzero_midx1234s([1 2],:));
even12 = evenidx(mode_info.nonzero_midx1234s([1 2],:));
odd34 = oddidx(mode_info.nonzero_midx1234s([3 4],:));
even34 = evenidx(mode_info.nonzero_midx1234s([3 4],:));

SRa_midx = cat(2, [odd12; odd34],...
                  [odd12; even34],...
                  [even12; odd34],...
                  [even12; even34]);
SRa = repmat(mode_info.SRa,4,1,1);

SRa_info = mode_info;

% Sort SR indices
[sort_SRa_midx,sort_idx] = sortrows(SRa_midx.');
SRa_info.nonzero_midx1234s = sort_SRa_midx.';
SRa_info.SRa = SRa(sort_idx);
[SRa_info.nonzero_midx1234s,SRa_info.SRa,...
 SRa_info.beginning_nonzero,SRa_info.ending_nonzero] = refine_polarized_S(SRa_info.nonzero_midx1234s,SRa_info.SRa,...
                                                                          num_modes,...
                                                                          use_gpu);

%% SK
odd1 = oddidx(mode_info.nonzero_midx1234s(1,:)); even1 = evenidx(mode_info.nonzero_midx1234s(1,:));
odd2 = oddidx(mode_info.nonzero_midx1234s(2,:)); even2 = evenidx(mode_info.nonzero_midx1234s(2,:));
odd3 = oddidx(mode_info.nonzero_midx1234s(3,:)); even3 = evenidx(mode_info.nonzero_midx1234s(3,:));
odd4 = oddidx(mode_info.nonzero_midx1234s(4,:)); even4 = evenidx(mode_info.nonzero_midx1234s(4,:));

switch ellipticity
    case 0 % linear polarizations
        odd23 = oddidx(mode_info.nonzero_midx1234s([2 3],:));
        even23 = evenidx(mode_info.nonzero_midx1234s([2 3],:));

        SK_midx = cat(2, [odd12; odd34],...        % SR
                         [even12; even34],...      % SR
                         [odd12; even34],...       % 2/3*SR
                         [even12; odd34],...       % 2/3*SR
                         [odd1; even23; odd4],...  % 1/3*SR
                         [even1; odd23; even4]);   % 1/3*SR
        SK = mode_info.SRa.*[1 1 2/3 2/3 1/3 1/3];
    case 1 % circular polarization
        SK_midx = cat(2, [ odd1;  odd2;  odd3;  odd4],...
                         [ odd1;  odd2; even3; even4],...
                         [ odd1; even2;  odd3; even4],...
                         [even1;  odd2; even3;  odd4],...
                         [even1; even2;  odd3;  odd4],...
                         [even1; even2; even3; even4]);
        Sk_term = [0 1 1 1 1 0];
        SRa_term = [1 1 0 0 1 1];
        SK = mode_info.SRa.*(2/3*SRa_term+1/3*Sk_term);
    otherwise % elliptical polarization
        r = ellipticity; oo = (1-r^2)/(1+r^2); ee = -oo; oe = 2*r/(1+r^2);
        SK_midx = cat(2, [ odd1;  odd2;  odd3;  odd4],...
                         [ odd1;  odd2;  odd3; even4],...
                         [ odd1;  odd2; even3;  odd4],...
                         [ odd1; even2;  odd3;  odd4],...
                         [even1;  odd2;  odd3;  odd4],...
                         [ odd1;  odd2; even3; even4],...
                         [ odd1; even2;  odd3; even4],...
                         [even1;  odd2;  odd3; even4],...
                         [ odd1; even2; even3;  odd4],...
                         [even1;  odd2; even3;  odd4],...
                         [even1; even2;  odd3;  odd4],...
                         [ odd1; even2; even3; even4],...
                         [even1;  odd2; even3; even4],...
                         [even1; even2;  odd3; even4],...
                         [even1; even2; even3;  odd4],...
                         [even1; even2; even3; even4]);
        Sk_term = [oo^2, oo*oe, oo*oe, oo*oe, oo*oe, ...
                   oe^2, oe^2, oo*ee, oo*ee, oe^2, oe^2, ...
                   ee*oe, ee*oe, ee*oe, ee*oe, ee^2];
        SRa_term = [1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1];
        SK = mode_info.SRa.*(2/3*SRa_term+1/3*Sk_term);
end

[sort_SK_midx,sort_idx] = sortrows(SK_midx.');
SK_info.nonzero_midx1234s = sort_SK_midx.';
SK_info.SK = SK(sort_idx);
[SK_info.nonzero_midx1234s,SK_info.SK,...
 SK_info.beginning_nonzero,SK_info.ending_nonzero] = refine_polarized_S(SK_info.nonzero_midx1234s,SK_info.SK,...
                                                                        num_modes,...
                                                                        use_gpu);

if single_mode
    SK_info.SK = SK_info.SK.'; % 标量时转列
end

%% SRb
if include_anisotropic_Raman
    switch ellipticity
        case 0 % linear
            SRb_midx = cat(2, [ odd12;  odd34],...
                              [even12; even34],...
                              [ odd1; even2;  odd3; even4],...
                              [even1;  odd2;  odd3; even4],...
                              [ odd1; even2; even3;  odd4],...
                              [even1;  odd2; even3;  odd4]);
            SRb = mode_info.SRa.*[1 1 1/2 1/2 1/2 1/2];
        case 1 % circular
            SRb_midx = cat(2, [ odd1;  odd2;  odd3;  odd4],...
                              [ odd1;  odd2; even3; even4],...
                              [ odd1; even2;  odd3; even4],...
                              [even1;  odd2; even3;  odd4],...
                              [even1; even2;  odd3;  odd4],...
                              [even1; even2; even3; even4]);
            SRb = mode_info.SRa.*[1/2 1/2 1 1 1/2 1/2];
        otherwise % elliptical
            SRb_midx = SK_midx;
            Srb_term = [1 0 0 0 0 0 1 0 0 1 0 0 0 0 0 1];
            SRb = mode_info.SRa.*(1/2*(Srb_term+Sk_term));
    end

    [sort_SRb_midx,sort_idx] = sortrows(SRb_midx.');
    SRb_info.nonzero_midx1234s = sort_SRb_midx.';
    SRb_info.SRb = SRb(sort_idx); 
    [SRb_info.nonzero_midx1234s,SRb_info.SRb,...
     SRb_info.beginning_nonzero,SRb_info.ending_nonzero] = refine_polarized_S(SRb_info.nonzero_midx1234s,SRb_info.SRb,...
                                                                              num_modes,...
                                                                              use_gpu);
    
    if single_mode
        SRb_info.SRb = SRb_info.SRb.';
    end
else
    SRb_info = [];
end

%% midx_34s: CPU 下 Raman 计算用
if isfield(mode_info,'nonzero_midx34s')
    SRa_midx34s = [odd34 even34];
    SRa_info.nonzero_midx34s = sortrows(SRa_midx34s.').';
    if include_anisotropic_Raman
        SRb_midx34s = cat(2, odd34, even34, [ odd3; even4], [even3;  odd4]);
        SRb_info.nonzero_midx34s = sortrows(SRb_midx34s.').';
    end
end
end

function n = size_unique_modes(nonzero_midx1234s)
% 估计模式数（按索引最大值）
n = double(max(nonzero_midx1234s(:)));
end

function rev_idx = reverse_linear_indexing(idx,n)
rev_matrix = permute(reshape(1:n^4,n,n,n,n),[4 3 2 1]);
rev_idx = rev_matrix(idx);
end

function [beginning_nonzero,ending_nonzero] = beginning_idx(nonzero_midx1234s,num_modes)
beginning_nonzero = zeros(num_modes,num_modes);
ending_nonzero = zeros(num_modes,num_modes);
for midx1 = 1:num_modes
    beginning_nonzero_midx1 = find(nonzero_midx1234s(1,:) == midx1,1);
    if ~isempty(beginning_nonzero_midx1)
        for midx2 = 1:num_modes
            beginning_nonzero_midx2 = find(nonzero_midx1234s(2,beginning_nonzero_midx1:end) == midx2,1);
            if ~isempty(beginning_nonzero_midx2) && nonzero_midx1234s(1,beginning_nonzero_midx1 + beginning_nonzero_midx2 -1) == midx1
                beginning_nonzero(midx1,midx2) = beginning_nonzero_midx1 + beginning_nonzero_midx2 -1;

                if midx1 == num_modes && midx2 == num_modes
                    ending_nonzero(midx1,midx2) = size(nonzero_midx1234s,2)+1;
                else
                    ending_nonzero_midx2 = find(nonzero_midx1234s(2,beginning_nonzero(midx1,midx2):end) ~= midx2,1);
                    ending_nonzero(midx1,midx2) = beginning_nonzero(midx1,midx2) + ending_nonzero_midx2 -1;
                end
            end
        end
    end
end
beginning_nonzero = uint32(beginning_nonzero');
ending_nonzero    = uint32(ending_nonzero');
end

function [nonzero_midx1234s,S,...
          beginning_nonzero,ending_nonzero] = refine_scalar_S(nonzero_midx1234s,S,...
                                                              num_modes,...
                                                              use_gpu)
%REFINE_SCALAR_S 保持你原逻辑（仅整理）
[beginning_nonzero,ending_nonzero] = beginning_idx(nonzero_midx1234s,num_modes);

if use_gpu
    for midx1 = 1:num_modes
        for midx2 = 1:num_modes
            if beginning_nonzero(midx1,midx2) ~= 0
                for i = beginning_nonzero(midx1,midx2):(ending_nonzero(midx1,midx2)-2)
                    if nonzero_midx1234s(3,i) < nonzero_midx1234s(4,i)
                        duplicate_idx = find(ismember(nonzero_midx1234s([3,4],(i+1):(ending_nonzero(midx1,midx2)-1))', ...
                                              [nonzero_midx1234s(4,i),nonzero_midx1234s(3,i)], 'rows'),1);
                        S(duplicate_idx + i) = 0;
                    end
                end
            end
        end
    end
    to_be_remove = (S==0);
    nonzero_midx1234s = nonzero_midx1234s(:,~to_be_remove);
    S = S(~to_be_remove);
    [beginning_nonzero,ending_nonzero] = beginning_idx(nonzero_midx1234s,num_modes);
end
end

function [nonzero_midx1234s,S,...
          beginning_nonzero,ending_nonzero] = refine_polarized_S(nonzero_midx1234s,S,...
                                                                 num_modes,...
                                                                 use_gpu)
%REFINE_POLARIZED_S 保持你原逻辑（仅整理）
[beginning_nonzero,ending_nonzero] = beginning_idx(nonzero_midx1234s,num_modes);

if use_gpu
    for midx1 = 1:num_modes
        for midx2 = 1:num_modes
            if beginning_nonzero(midx1,midx2) ~= 0
                for i = beginning_nonzero(midx1,midx2):(ending_nonzero(midx1,midx2)-2)
                    if nonzero_midx1234s(3,i) < nonzero_midx1234s(4,i) && mod(nonzero_midx1234s(3,i),2) == mod(nonzero_midx1234s(4,i),2)
                        duplicate_idx = find(ismember(nonzero_midx1234s([3,4],(i+1):(ending_nonzero(midx1,midx2)-1))', ...
                                              [nonzero_midx1234s(4,i),nonzero_midx1234s(3,i)], 'rows'),1);
                        S(duplicate_idx + i) = 0;
                    end
                end
            end
        end
    end
    to_be_remove = (S==0);
    nonzero_midx1234s = nonzero_midx1234s(:,~to_be_remove);
    S = S(~to_be_remove);
    [beginning_nonzero,ending_nonzero] = beginning_idx(nonzero_midx1234s,num_modes);
end
end
