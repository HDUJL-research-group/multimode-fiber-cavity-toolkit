function A = normalize_columns(A)
cn = sqrt(sum(abs(A).^2,1));
A = A ./ max(cn, eps);
end
