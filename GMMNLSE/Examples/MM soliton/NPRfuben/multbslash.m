function X = multbslash(A, B)
%MULTBSLASH Page-wise matrix left division for CPU/GPU arrays.
%
%   X = MULTBSLASH(A, B)
%
% Solves, page by page:
%   X(:,:,k,...) = A(:,:,k,...) \ B(:,:,k,...)
%
% Supports:
%   A: [m, m, p1, p2, ...]
%   B: [m, n, p1, p2, ...]
%
% Returns:
%   X: [m, n, p1, p2, ...]
%
% Notes:
%   - For GPU arrays, uses pagefun(@mldivide, ...) when available.
%   - For CPU arrays, uses pagemldivide if available; otherwise falls back
%     to an explicit page loop.
%   - This file is added to repair the missing dependency used by
%     stepping_MPA_MMGaussianGain_adaptive.m.

    narginchk(2,2);

    assert(ndims(A) >= 2, 'multbslash:InvalidA', 'A must have at least 2 dimensions.');
    assert(ndims(B) >= 2, 'multbslash:InvalidB', 'B must have at least 2 dimensions.');

    szA = size(A);
    szB = size(B);

    assert(szA(1) == szA(2), 'multbslash:SquareA', ...
        'A must be square in its first two dimensions.');
    assert(szA(1) == szB(1), 'multbslash:InnerDimMismatch', ...
        'size(A,1) must equal size(B,1).');

    tailA = szA(3:end);
    tailB = szB(3:end);

    if isempty(tailA), tailA = 1; end
    if isempty(tailB), tailB = 1; end

    assert(isequal(tailA, tailB), 'multbslash:PageDimsMismatch', ...
        'Page dimensions of A and B must match.');

    % ---------- GPU path ----------
    if isa(A, 'gpuArray') || isa(B, 'gpuArray')
        if ~isa(A, 'gpuArray')
            A = gpuArray(A);
        end
        if ~isa(B, 'gpuArray')
            B = gpuArray(B);
        end
        X = pagefun(@mldivide, A, B);
        return;
    end

    % ---------- CPU fast path ----------
    if exist('pagemldivide', 'builtin') == 5 || exist('pagemldivide', 'file') == 2
        X = pagemldivide(A, B);
        return;
    end

    % ---------- CPU compatibility path ----------
    m = szA(1);
    n = szB(2);

    if numel(szA) < 3
        X = A \ B;
        return;
    end

    numPages = prod(szA(3:end));

    A3 = reshape(A, m, m, numPages);
    B3 = reshape(B, m, n, numPages);

    X3 = zeros(m, n, numPages, 'like', A + B);

    for k = 1:numPages
        X3(:,:,k) = A3(:,:,k) \ B3(:,:,k);
    end

    X = reshape(X3, [m, n, szA(3:end)]);
end