function [frac_in, fcent_THz, fcenter_THz, f0_THz] = diag_filter_overlap_cpu(U, dt_ps, f0_THz, center_nm, fwhm_nm, ord)
U = double(gather_if_needed(U));
Nt = size(U,1);
df_THz = 1/(Nt * dt_ps);
f_THz = ((-Nt/2):(Nt/2-1)).' * df_THz + f0_THz;
F = fftshift(fft(U, [], 1), 1);
S = sum(abs(F).^2, 2);

fcenter_THz = 299792.458 / center_nm;
if nargin < 6 || isempty(ord), ord = 1; end
f_left  = 299792.458 / (center_nm + fwhm_nm/2);
f_right = 299792.458 / (center_nm - fwhm_nm/2);
fwhm_THz = abs(f_right - f_left);
alpha = log(2) / ((fwhm_THz/2)^(2*ord));
pass = exp(-alpha * abs(f_THz - fcenter_THz).^(2*ord));

denom = max(sum(S), realmin('double'));
frac_in = sum(S .* pass) / denom;
fcent = sum(S .* f_THz) / denom;
fcent_THz = fcent;
f0_THz = f0_THz;
end
