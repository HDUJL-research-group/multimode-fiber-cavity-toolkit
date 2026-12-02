function [dspec, S_now] = compute_spectral_drift_metric(U, S_prev)
%COMPUTE_SPECTRAL_DRIFT_METRIC Compare normalized spectra between rounds.
%
% dspec 采用归一化 L2 差异：
%   ||S_now - S_prev||_2 / ||S_now||_2

    S_now = [];

    if nargin < 1 || isempty(U)
        dspec = NaN;
        return;
    end

    U = double(gather_if_needed(U));
    if ndims(U) ~= 2
        dspec = NaN;
        return;
    end

    Uf = fftshift(fft(ifftshift(U, 1), [], 1), 1);
    S_now = sum(abs(Uf).^2, 2);
    S_now = double(S_now(:));

    ssum = sum(S_now);
    if ~isfinite(ssum) || ssum <= 0
        dspec = NaN;
        return;
    end

    S_now = S_now / ssum;

    if nargin < 2 || isempty(S_prev)
        dspec = NaN;
        return;
    end

    S_prev = double(gather_if_needed(S_prev));
    S_prev = S_prev(:);

    if numel(S_prev) ~= numel(S_now)
        dspec = NaN;
        return;
    end

    den = norm(S_now);
    if ~isfinite(den) || den <= 0
        dspec = NaN;
        return;
    end

    dspec = norm(S_now - S_prev) / den;
end

function out = gather_if_needed(x)
    if isa(x, 'gpuArray')
        out = gather(x);
    else
        out = x;
    end
end
