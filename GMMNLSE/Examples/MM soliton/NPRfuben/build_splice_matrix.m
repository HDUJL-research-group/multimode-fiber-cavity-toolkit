function [T_A2B, T_B2A, metr] = build_splice_matrix(folderA, folderB, M)
[xB, firstB] = load_transverse_mode(folderB, 1);
dxB = xB(2) - xB(1);
[XB, YB] = meshgrid(xB, xB);

NB = numel(xB);
PhiB = zeros(NB, NB, M);
PhiB(:,:,1) = firstB;
for n = 2:M
    [xMode, PhiB(:,:,n)] = load_transverse_mode(folderB, n);
    assert(numel(xMode) == NB && max(abs(xMode - xB)) < 1e-9, ...
        'NPR:InconsistentModeGrid', 'Mode grids are inconsistent in %s.', folderB);
end

O = zeros(M,M);
for m = 1:M
    [xA, phiA] = load_transverse_mode(folderA, m);
    [XA, YA] = meshgrid(xA, xA);
    phiAonB = interp2(XA, YA, phiA, XB, YB, 'linear', 0);
    Enorm = sum(abs(phiAonB(:)).^2) * dxB^2;
    if Enorm > 0
        phiAonB = phiAonB / sqrt(Enorm);
    end
    for n = 1:M
        O(n,m) = sum(sum(conj(PhiB(:,:,n)) .* phiAonB, 1), 2) * dxB^2;
    end
end

[U, S, V] = svd(O, 'econ');
T_A2B = U * V';
T_A2B = normalize_columns(T_A2B);
T_B2A = T_A2B';

metr = struct('sv', diag(S).', 'cond', S(1,1)/max(S(end,end), eps), 'O_norm', norm(O));
end
