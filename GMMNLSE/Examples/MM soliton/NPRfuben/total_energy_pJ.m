function E_pJ = total_energy_pJ(U, dt_ps)
%TOTAL_ENERGY_PJ Robust total energy in pJ.
% U can be CPU or gpuArray, real/complex, any 2-D shape.

    validateattributes(dt_ps, {'numeric'}, {'scalar','real','finite','positive'}, ...
        mfilename, 'dt_ps');

    s = sum(abs(U).^2, 'all');

    if isa(s, 'gpuArray')
        s = gather(s);
    end

    E_pJ = double(s) * double(dt_ps);
end