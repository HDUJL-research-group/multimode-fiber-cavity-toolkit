function dAdz=ordered_tmf_nonlinear_rhs(Aw,sim,SK,SR,haw,prefactor)
% Exact ordered scalar Kerr + stimulated Raman. No term averaging/deletion.
% Raman convolution is applied to the nine pair products before contraction;
% linearity makes this algebraically equal to convolution after contraction.
A=fft(Aw,[],1);[N,M]=size(A);map=sim.NLmap;
assert(sim.scalar && ~sim.include_sponRS && ismember(M,[2 3]));
assert(isfield(SK,'NLmap') && map.ordered_terms_preserved);
C=cast(full(map.C),'like',real(A));
X=A(:,map.k).*A(:,map.l).*conj(A(:,map.m));K=X*C;
if sim.Raman_model~=0
    assert(sim.Raman_model==1,'Only isotropic Raman is qualified here.');
    [l,m]=ndgrid(1:M,1:M);
    pairs=A(:,l(:)).*conj(A(:,m(:)));
    pairs=fft(reshape(haw,N,1).*ifft(pairs,[],1),[],1);
    idx=double(SR.nonzero_midx1234s);coeff=cast(SR.SRa(:),'like',real(A));
    for q=1:numel(coeff)
        j=idx(1,q);k=idx(2,q);p=idx(3,q)+(idx(4,q)-1)*M;
        K(:,j)=K(:,j)+coeff(q)*A(:,k).*pairs(:,p);
    end
end
dAdz=prefactor.*ifft(K,[],1);
end
