function W = make_time_window(Nt, dt_ps, Tps, likeA)
t_ps = ((-Nt/2):(Nt/2-1)).' * dt_ps;
w = exp(-(abs(t_ps)/(0.45*Tps)).^12);
if nargin < 4 || isempty(likeA)
    W = w;
else
    W = cast_like_vector(w, likeA);
end
end
