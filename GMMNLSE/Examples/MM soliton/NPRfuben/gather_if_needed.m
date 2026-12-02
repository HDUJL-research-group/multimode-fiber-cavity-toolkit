function x = gather_if_needed(x)
if isa(x,'gpuArray')
    x = gather(x);
end
end
