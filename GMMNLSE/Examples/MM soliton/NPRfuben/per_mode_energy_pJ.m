function Em_pJ = per_mode_energy_pJ(U, dt_ps)
%PER_MODE_ENERGY_PJ Per-mode energy in pJ.
% Convention: fields are Nt x M. If input appears to be M x Nt with small M,
% it is transposed automatically.

    validateattributes(dt_ps, {'numeric'}, {'scalar','real','finite','positive'}, ...
        mfilename, 'dt_ps');

    if isempty(U)
        Em_pJ = [];
        return;
    end

    if ndims(U) ~= 2
        error('per_mode_energy_pJ:InputMustBe2D', 'U must be a 2-D matrix.');
    end

    [n1, n2] = size(U);

    % Heuristic: if first dimension looks like mode count and second looks like time samples,
    % transpose to Nt x M.
    if n1 <= 16 && n2 > n1
        U = U.';
    end

    s = sum(abs(U).^2, 1);

    if isa(s, 'gpuArray')
        s = gather(s);
    end

    Em_pJ = double(s) * double(dt_ps);
end