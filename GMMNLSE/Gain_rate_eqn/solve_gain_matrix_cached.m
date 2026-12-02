function [pump_next,G,N2]=solve_gain_matrix_cached(A,pump,dz,P)
% Exact matrix contraction of the eligible original steady-state gain route.
% Off-diagonal modal coherences and all transverse grid cells are retained.
assert(size(A,1)==P.N && size(A,2)==P.nm);
pages=size(A,3);E=A*P.field_scale;ET=permute(E,[2 1 3]);Ec=conj(E);
Sa=pagemtimes(ET,Ec.*P.wa);Se=pagemtimes(ET,Ec.*P.we);
Ra=real(P.O*reshape(Sa,P.nm^2,pages));Re=real(P.O*reshape(Se,P.nm^2,pages));
p0=reshape(pump,1,[]);
ta=P.eta*(P.pa.*p0)+Ra;te=P.pe.*p0+Re;
n=P.Ntotal.*ta./(ta+te+P.inv_tau);
F2=reshape((P.O.'*n)*P.dx2,P.nm,P.nm,pages);
% The transverse overlap contraction uses transpose, NOT conjugate transpose.
G=(P.total.*pagemtimes(A,F2)-P.abs.*pagemtimes(A,P.F))*(dz*1e6/2);
gamma2=(P.Op.'*n)*P.dx2;
fz=(gamma2*P.ptotal-P.GammaN*P.pabs).*p0*(dz*1e6);
if pages==1
    pn=p0+fz;
else
    fz(:,1)=fz(:,1)/2;
    pn=[p0(1),p0(1)+cumsum(fz(:,1:end-1),2)+fz(:,2:end)/2];
end
pump_next=reshape(pn,1,1,1,1,1,pages);
if P.active_only
    full_n=zeros(P.full_cells,pages,'like',n);full_n(P.active,:)=n;n=full_n;
end
N2=reshape(n,[P.xy 1 1 1 pages]);
end
