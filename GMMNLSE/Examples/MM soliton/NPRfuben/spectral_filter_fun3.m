function U = spectral_filter_fun3(U, f0_THz, dt_ps, par)
Nt = size(U,1);
M = size(U,2);
if Nt == 0 || M == 0
    return;
end

df_THz = 1/(Nt*dt_ps);
f_THz  = f0_THz + ((-Nt/2):(Nt/2-1)).' * df_THz;
center_nm = getf(par,'center_nm', 299792.458 / f0_THz);
ord = max(1, getf(par,'order',1));
IL_amp = 10^(-getf(par,'IL_dB',0)/20);

f_center_THz = 299792.458 / center_nm;
FWHM_nm = getf(par,'FWHM_nm', []);
alpha = [];
if ~isempty(FWHM_nm)
    f_left  = 299792.458 / (center_nm + FWHM_nm/2);
    f_right = 299792.458 / (center_nm - FWHM_nm/2);
    fwhm_THz = abs(f_right - f_left);
    alpha = log(2) / ((fwhm_THz/2)^(2*ord));
end

H_amp = ones(Nt,1);
typ = lower(getf(par,'type','bandpass'));
switch typ
    case 'bandpass'
        assert(~isempty(alpha), 'bandpass requires FWHM_nm.');
        H_amp = IL_amp * exp(-alpha * abs(f_THz - f_center_THz).^(2*ord));
    case {'flat_loss', 'flat', 'attenuator'}
        % Frequency-independent counterfactual loss.  The amplitude
        % transmission is set by IL_dB, so the energy transmission is
        % 10^(-IL_dB/10).
        H_amp = IL_amp * ones(Nt, 1);
    case {'none', 'bypass'}
        H_amp = ones(Nt, 1);
    case 'notch'
        assert(~isempty(alpha), 'notch requires FWHM_nm.');
        notch = exp(-alpha * abs(f_THz - f_center_THz).^(2*ord));
        depth_a = 10^(-getf(par,'depth_dB',30)/20);
        H_amp = IL_amp * (1 - (1 - depth_a).*notch);
    case 'lowpass'
        assert(~isempty(alpha), 'lowpass requires FWHM_nm.');
        H_amp = IL_amp * exp(-alpha * max(f_THz - f_center_THz, 0).^(2*ord));
    case 'highpass'
        assert(~isempty(alpha), 'highpass requires FWHM_nm.');
        H_amp = IL_amp * exp(-alpha * max(f_center_THz - f_THz, 0).^(2*ord));
    otherwise
        error('Unknown filter type: %s', typ);
end

H_amp = min(1, max(0, real(H_amp)));
F = fftshift(fft(U, [], 1), 1);
Hc = cast_like_vector(H_amp, U);
F = F .* Hc;
U = ifft(ifftshift(F, 1), [], 1);

a_mode = ones(1,M);
if isfield(par,'mode_atten_dB') && ~isempty(par.mode_atten_dB)
    a_mode = a_mode .* 10.^(-double(par.mode_atten_dB(:))'/20);
end
if isfield(par,'mode_atten_amp') && ~isempty(par.mode_atten_amp)
    a_mode = a_mode .* double(par.mode_atten_amp(:))';
end
a_mode = min(1, max(0, real(a_mode)));
U = bsxfun(@times, U, cast_like_vector(a_mode, U));

if isfield(par,'mode_equalize_frac') && ~isempty(par.mode_equalize_frac)
    frac = double(par.mode_equalize_frac(:))';
    frac(frac < 0) = 0;
    frac = frac / max(sum(frac), eps);
    eta  = min(1, max(0, getf(par,'eq_eta',0.3)));
    maxA = max(0, getf(par,'mode_maxAtten_dB',20));
    maxA_amp = 10^(-maxA/20);

    E_m = per_mode_energy_pJ(U, dt_ps);
    E_tot = sum(E_m);
    if E_tot > 0
        E_tar = frac * E_tot;
        scale2 = (1-eta) + eta*(E_tar./max(E_m,eps));
        a_eq = sqrt(min(1, max(scale2, 0)));
        a_eq = max(a_eq, maxA_amp*ones(size(a_eq)));
        U = bsxfun(@times, U, cast_like_vector(a_eq, U));
        if getf(par,'verbose',false)
            fprintf('[AGC] a_eq=');
            fprintf('%.3f ', a_eq);
            fprintf('\n');
        end
    end
end
end
