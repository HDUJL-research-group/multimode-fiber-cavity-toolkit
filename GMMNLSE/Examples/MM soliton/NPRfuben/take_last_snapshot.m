function U2 = take_last_snapshot(U)
if ndims(U) == 3
    U2 = U(:,:,end);
else
    U2 = U;
end
end
