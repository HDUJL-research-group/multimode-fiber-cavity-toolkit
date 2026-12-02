function [T_in2out, metr] = build_projection_matrix(folderIn, folderOut, Min, Mout, varargin)
%BUILD_PROJECTION_MATRIX Build lossy overlap-projection matrix.
%
% The returned matrix maps row-vector modal coefficients as
%   U_out = U_in * T_in2out
% where U_in is Nt x Min and U_out is Nt x Mout.
%
% Unlike build_splice_matrix, this routine keeps the raw modal-overlap
% loss, so it can be used to model spatial filtering such as MMF -> SMF.
%
% Optional name-value pairs:
%   'in_shift_um'  : [dx dy] shift applied to the input modes on the output
%                    grid before overlap evaluation. Useful for modeling
%                    imperfect SMF -> MMF launch alignment.
%   'out_shift_um' : [dx dy] shift applied to the output modes.

    ip = inputParser;
    ip.addParameter('in_shift_um', [0 0]);
    ip.addParameter('out_shift_um', [0 0]);
    ip.parse(varargin{:});
    in_shift_um = double(ip.Results.in_shift_um(:).');
    out_shift_um = double(ip.Results.out_shift_um(:).');
    if numel(in_shift_um) < 2
        in_shift_um(2) = 0;
    end
    if numel(out_shift_um) < 2
        out_shift_um(2) = 0;
    end

    [xOut, PhiOut] = load_modes_on_native_grid_local(folderOut, Mout);
    PhiOut = shift_modes_on_grid_local(PhiOut, xOut, out_shift_um);
    [~, PhiInOnOut] = load_modes_interpolated_local(folderIn, Min, xOut, in_shift_um);

    dx = xOut(2) - xOut(1);
    O = zeros(Mout, Min);
    for n = 1:Mout
        phiOut = PhiOut(:,:,n);
        for m = 1:Min
            phiIn = PhiInOnOut(:,:,m);
            O(n,m) = sum(sum(conj(phiOut) .* phiIn, 1), 2) * dx^2;
        end
    end

    T_in2out = O.';

    colNorm = sqrt(sum(abs(T_in2out).^2, 1));
    rowNorm = sqrt(sum(abs(T_in2out).^2, 2));
    metr = struct();
    metr.overlap = O;
    metr.in_to_out_power = sum(abs(T_in2out).^2, 2).';
    metr.out_mode_norm = colNorm(:).';
    metr.in_mode_norm = rowNorm(:).';
    metr.max_abs = max(abs(T_in2out(:)));
end

function [x, Phi] = load_modes_on_native_grid_local(folder, M)
    x = [];
    Phi = [];

    for k = 1:M
        [xk, phik] = load_transverse_mode(folder, k);

        if isempty(x)
            x = xk;
            N = numel(x);
            Phi = zeros(N, N, M);
        else
            assert(numel(xk) == numel(x) && max(abs(xk - x)) < 1e-9, ...
                'Mode grids are inconsistent in %s.', folder);
        end

        Phi(:,:,k) = normalize_mode_local(phik, x);
    end
end

function [xTarget, PhiInterp] = load_modes_interpolated_local(folder, M, xTarget, shift_um)
    if isempty(xTarget)
        error('Target grid cannot be empty.');
    end
    if nargin < 4 || isempty(shift_um)
        shift_um = [0 0];
    end

    dx = xTarget(2) - xTarget(1);
    [XT, YT] = meshgrid(xTarget, xTarget);
    N = numel(xTarget);
    PhiInterp = zeros(N, N, M);

    for k = 1:M
        [xk, phik] = load_transverse_mode(folder, k);

        [XK, YK] = meshgrid(xk, xk);
        phiOnTarget = interp2(XK, YK, phik, XT - shift_um(1), YT - shift_um(2), 'linear', 0);
        phiOnTarget = phiOnTarget / sqrt(max(sum(abs(phiOnTarget(:)).^2) * dx^2, eps));
        PhiInterp(:,:,k) = phiOnTarget;
    end
end

function PhiShift = shift_modes_on_grid_local(Phi, x, shift_um)
    if nargin < 3 || isempty(shift_um) || all(abs(shift_um) < eps)
        PhiShift = Phi;
        return;
    end

    [XT, YT] = meshgrid(x, x);
    dx = x(2) - x(1);
    M = size(Phi, 3);
    PhiShift = zeros(size(Phi));

    for k = 1:M
        phi = Phi(:,:,k);
        phiShift = interp2(XT, YT, phi, XT - shift_um(1), YT - shift_um(2), 'linear', 0);
        PhiShift(:,:,k) = phiShift / sqrt(max(sum(abs(phiShift(:)).^2) * dx^2, eps));
    end
end

function phi = normalize_mode_local(phi, x)
    dx = x(2) - x(1);
    phi = phi / sqrt(max(sum(abs(phi(:)).^2) * dx^2, eps));
end
