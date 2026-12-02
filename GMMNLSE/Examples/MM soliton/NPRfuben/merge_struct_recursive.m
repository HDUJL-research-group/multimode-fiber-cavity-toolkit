function out = merge_struct_recursive(base, override)
out = base;
if ~isstruct(override)
    return;
end
fn = fieldnames(override);
for k = 1:numel(fn)
    f = fn{k};
    if isfield(base, f) && isstruct(base.(f)) && isstruct(override.(f))
        out.(f) = merge_struct_recursive(base.(f), override.(f));
    else
        out.(f) = override.(f);
    end
end
end
