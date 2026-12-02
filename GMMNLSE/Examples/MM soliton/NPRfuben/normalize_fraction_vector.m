function frac = normalize_fraction_vector(frac, M)
frac = frac(:).';
if isempty(frac)
    frac = ones(1, M) / M;
else
    if numel(frac) < M
        frac = [frac, zeros(1, M-numel(frac))];
    else
        frac = frac(1:M);
    end
    frac(frac < 0) = 0;
    s = sum(frac);
    if s <= 0
        frac = ones(1, M) / M;
    else
        frac = frac / s;
    end
end
end
