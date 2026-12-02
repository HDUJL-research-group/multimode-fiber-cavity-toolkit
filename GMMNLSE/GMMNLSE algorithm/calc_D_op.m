function [D_op,sim] = calc_D_op(fiber,sim,Nt,dt,omegas,fields)
%D_OP It computes the dispersion operator used in GMMNLSE
% 关键修复：sim.betas 只作为 CPU 标量保存；此处用时再 cast 到 betas/omegas 的设备与精度

% -------- helper：把 x 转成和 like 同“设备+精度” --------
    function y = toLike(x, like)
        if isa(like,'gpuArray')
            y = gpuArray( feval(classUnderlying(like), gather(x)) );
        else
            if isa(x,'gpuArray'), x = gather(x); end
            y = feval(class(like), x);
        end
    end

% 统一一个 CPU 版本的 sim_betas（可能不存在）
sb_cpu = [];
if isfield(sim,'betas') && ~isempty(sim.betas)
    try
        sb_cpu = gather(sim.betas);               % 保证回到 CPU
    catch
        sb_cpu = sim.betas;                       % 已是 CPU
    end
    sb_cpu = sb_cpu(:);                           % 列向量
end

% The dispersion term in the GMMNLSE, in frequency space
if any(size(fiber.betas) == Nt)
    % ---- 情况1：betas 给的是随频率的曲线 (Nt×nm) ----
    if size(fiber.betas,2) == Nt % betas 应该是列
        fiber.betas = fiber.betas.';
    end

    if ~isfield(sim,'betas') || isempty(sim.betas)
        % 根据输入脉冲频谱拟合 beta0/beta1（保存为 CPU 常量）
        fftshift_omegas = fftshift(omegas,1);
        spectrum = sum(abs(fftshift(ifft(fields),1)).^2,2);
        omega0 = sum(fftshift_omegas.*spectrum)/sum(spectrum);
        omega_range = 1/dt;
        mask = fftshift_omegas>omega0-omega_range/5 & fftshift_omegas<omega0+omega_range/5;

        fit_order = max(2,min(7,sum(mask)-1)); % 2~7
        [p,~,mu] = polyfit(fftshift_omegas(mask),real(fiber.betas(mask,1)),fit_order);
        sb_cpu = [p(end); p(end-1)];
        sb_cpu = [sb_cpu(1)-sb_cpu(2)*mu(1)/mu(2); sb_cpu(2)/mu(2)];
        sim.betas = sb_cpu;                     % ★ 只存 CPU 版，避免 GPU 句柄跨调用
    end

    % 用时再转到和 omegas 同设备/精度
    if isempty(sb_cpu), sb_cpu = sim.betas; end
    sb_like = toLike(sb_cpu, omegas);           % 2×1，与 omegas 同类
    D_op = 1i*(ifftshift(fiber.betas,1) - (sb_like(1) + sb_like(2)*omegas));

elseif size(fiber.betas,1) < 20
    % ---- 情况2：betas 给的是泰勒系数 (n×nm)，n<20 ----
    if ~isfield(sim,'betas') || isempty(sim.betas)
        sim.betas = real(gather(fiber.betas([1 2],1)));   % ★ 存 CPU 版
        sb_cpu    = sim.betas;
    else
        if isempty(sb_cpu), sb_cpu = sim.betas; end
    end

    betas = fiber.betas;
    sb_like = toLike(sb_cpu, omegas);         % 用 omegas 来决定设备与精度，最安全
               % cast 成与 betas 同设备/精度
    betas([1 2],:) = betas([1 2],:) - sb_like;            % 只在本地变量上减

    taylor_n    = permute(0:size(betas,1)-1,[1 3 2]);
    taylor_pow  = omegas.^taylor_n;
    D_op = sum( 1i./factorial(taylor_n).*permute(betas,[3 2 1]).*taylor_pow, 3);
    clear taylor_n taylor_pow
else
    error('GMMNLSE_propagate:betasError',...
          '"fiber.betas" can only have the size of (Nt,num_modes) or (num_Taylor_series_coeff,num_modes), where num_Taylor_series_coeff<20.');
end
end
