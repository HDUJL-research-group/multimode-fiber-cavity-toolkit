function p = percentile_vec(x, q)
x = x(:);
x = x(isfinite(x));
if isempty(x)
    p = 0;
    return;
end
x = sort(x, 'ascend');
if numel(x) == 1
    p = x;
    return;
end
q = min(max(q, 0), 100);
idx = 1 + (numel(x)-1) * q / 100;
lo = floor(idx);
hi = ceil(idx);
w = idx - lo;
p = (1-w) * x(lo) + w * x(hi);
end
