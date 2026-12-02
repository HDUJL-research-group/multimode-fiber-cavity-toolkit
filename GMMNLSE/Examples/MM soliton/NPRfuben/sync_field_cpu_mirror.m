function field = sync_field_cpu_mirror(field)
%SYNC_FIELD_CPU_MIRROR Make CPU copy authoritative and reset working copy.
%
% 用法：
%   field = sync_field_cpu_mirror(field);
%
% 作用：
%   1) 当前 field.fields 作为“此刻真值”
%   2) 回写到 field.fields_cpu
%   3) 把 field.fields 也重置为 CPU 数组
%
% 这样下一段若要上 GPU，就由 propagate_segment 再 fresh materialize。

    assert(isfield(field, 'fields') && ~isempty(field.fields), ...
        'sync_field_cpu_mirror:MissingFields', 'field.fields is missing.');

    X = field.fields;
    if isa(X, 'gpuArray')
        X = gather(X);
    end

    if isa(X, 'single')
        field.fields_cpu = complex(single(X));
    else
        field.fields_cpu = complex(double(X));
    end
    field.fields = field.fields_cpu;

    if isfield(field, 'dt') && ~isempty(field.dt)
        field.dt = double(field.dt);
    end
end
