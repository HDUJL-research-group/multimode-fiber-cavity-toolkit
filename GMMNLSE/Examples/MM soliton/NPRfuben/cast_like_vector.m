function Hc = cast_like_vector(v, like)
v = reshape(v, [], size(v,2));
if isa(like,'gpuArray')
    Hc = gpuArray(cast(v, classUnderlying(like)));
else
    Hc = cast(v, class(like));
end
end
