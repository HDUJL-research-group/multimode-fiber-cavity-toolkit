function v = fit_length(v, M, fillValue)
v = v(:).';
if isempty(v)
    v = fillValue * ones(1, M);
elseif numel(v) < M
    v = [v, fillValue * ones(1, M-numel(v))];
else
    v = v(1:M);
end
end
