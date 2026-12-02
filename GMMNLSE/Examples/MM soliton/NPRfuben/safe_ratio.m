function r = safe_ratio(a, b)
r = a / max(b, eps);
end
