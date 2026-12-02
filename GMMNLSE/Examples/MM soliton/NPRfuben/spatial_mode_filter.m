function U = spatial_mode_filter(U, keep_idx)
M = size(U,2);
kill = setdiff(1:M, keep_idx(:).');
if ~isempty(kill)
    U(:,kill) = 0;
end
end
