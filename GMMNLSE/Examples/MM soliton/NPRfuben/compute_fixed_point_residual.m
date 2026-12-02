function [fixRes, info] = compute_fixed_point_residual(U_curr, U_prev)
%COMPUTE_FIXED_POINT_RESIDUAL Time+phase-aligned fixed-point residual.
%
% 输出：
%   fixRes = 最优循环时间平移 + 全局相位对齐后的归一化残差
%   info.raw   = 未对齐残差
%   info.phase = 仅相位对齐残差
%   info.align = 时间+相位对齐残差
%   info.best_shift = 最优循环平移（沿时间维）
%   info.best_phi   = 最优全局相位

    info = struct('raw', NaN, 'phase', NaN, 'align', NaN, ...
                  'best_shift', NaN, 'best_phi', NaN);

    if nargin < 2 || isempty(U_prev) || isempty(U_curr)
        fixRes = NaN;
        return;
    end

    A = double(gather_if_needed(U_curr));
    B = double(gather_if_needed(U_prev));

    if ~isequal(size(A), size(B)) || ndims(A) ~= 2
        fixRes = NaN;
        return;
    end

    den = norm(A(:));
    if ~isfinite(den) || den <= 0
        fixRes = NaN;
        return;
    end

    info.raw = norm(A(:) - B(:)) / den;

    Bp = phase_align_local(A, B);
    info.phase = norm(A(:) - Bp(:)) / den;

    [Ba, bestShift, bestPhi] = time_phase_align_local(A, B);
    info.align = norm(A(:) - Ba(:)) / den;
    info.best_shift = bestShift;
    info.best_phi = bestPhi;

    fixRes = info.align;
end

function Bout = phase_align_local(A, B)
    c = sum(conj(A(:)) .* B(:));
    if ~isfinite(abs(c)) || abs(c) < eps
        phi = 0;
    else
        phi = angle(c);
    end
    Bout = B * exp(-1i*phi);
end

function [Bout, bestShift, bestPhi] = time_phase_align_local(A, B)
    Nt = size(A,1);

    Af = fft(A, [], 1);
    Bf = fft(B, [], 1);
    cc = ifft(sum(conj(Af) .* Bf, 2), [], 1);  % circular correlation over time

    [~, idx] = max(abs(cc));
    % This correlation reports the offset of B. Undo that offset to align B.
    bestShift = 1 - idx;

    Bs = circshift(B, bestShift, 1);

    c = sum(conj(A(:)) .* Bs(:));
    if ~isfinite(abs(c)) || abs(c) < eps
        bestPhi = 0;
    else
        bestPhi = angle(c);
    end

    Bout = Bs * exp(-1i*bestPhi);
end

function out = gather_if_needed(x)
    if isa(x, 'gpuArray')
        out = gather(x);
    else
        out = x;
    end
end
