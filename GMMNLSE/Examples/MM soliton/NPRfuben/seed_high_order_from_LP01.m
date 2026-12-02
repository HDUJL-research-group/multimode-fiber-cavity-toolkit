function U = seed_high_order_from_LP01(U, base_idx, frac, varargin)
p = inputParser;
p.addParameter('random_phase', true);
p.addParameter('preserve_total_energy', true);
p.parse(varargin{:});
opt = p.Results;

[~, M] = size(U);
others = setdiff(1:M, base_idx);
if M <= 1 || frac <= 0 || isempty(others)
    return;
end

Ebase = sum(sum(abs(U(:,base_idx)).^2, 1), 2);
Etot  = sum(sum(abs(U).^2, 1), 2);
if Etot <= 0 || Ebase <= 0
    return;
end

Eseed = min(frac * Etot, 0.5 * Ebase);
w = rand(1, numel(others));
w = w / sum(w);
if opt.random_phase
    ph = exp(1i*2*pi*rand(1,numel(others)));
else
    ph = ones(1,numel(others));
end
a_abs = sqrt((Eseed / max(Ebase, eps)) * w);
a_vec = a_abs .* ph;

for k = 1:numel(others)
    m = others(k);
    U(:,m) = U(:,m) + a_vec(k) .* U(:,base_idx);
end

if opt.preserve_total_energy
    scale = sqrt(max(Ebase - Eseed, 0) / max(Ebase, eps));
    U(:,base_idx) = scale .* U(:,base_idx);
end
end
