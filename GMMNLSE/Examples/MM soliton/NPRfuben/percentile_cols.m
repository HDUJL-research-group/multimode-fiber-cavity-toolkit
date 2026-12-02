function p = percentile_cols(X, q)
[~, M] = size(X);
p = zeros(1, M);
for m = 1:M
    p(m) = percentile_vec(X(:,m), q);
end
end
