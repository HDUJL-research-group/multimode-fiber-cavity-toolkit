function Uout = apply_splice(Uin, T)
[~, M] = size(Uin);
if size(T,1) ~= M
    error('apply_splice: size mismatch.');
end

if isa(Uin,'gpuArray')
    if ~isa(T,'gpuArray')
        T = gpuArray(T);
    end
    T = cast(T, classUnderlying(Uin));
else
    if isa(T,'gpuArray')
        T = gather(T);
    end
    T = cast(T, class(Uin));
end

Uout = Uin * T;
end
