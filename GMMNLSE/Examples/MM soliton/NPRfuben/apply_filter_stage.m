function [U, par, center_locked_nm] = apply_filter_stage(U, f0_THz, dt_ps, par, warmPar, center_locked_nm)
U_before = U;
verbose = getf(par, 'verbose', true);
filterType = lower(char(string(getf(par, 'type', 'bandpass'))));
isFlatLoss = any(strcmp(filterType, {'flat_loss', 'flat', 'attenuator'}));
isBypass = any(strcmp(filterType, {'none', 'bypass'}));

if ~(isFlatLoss || isBypass)
    [frac_in_pass, f_spec_THz, f_center_THz, f0_diag_THz] = ...
        diag_filter_overlap_cpu(U, dt_ps, f0_THz, par.center_nm, par.FWHM_nm, par.order);
    if verbose
        fprintf('[Filter DIAG] spectrum_center=%.3f THz, filter_center=%.3f THz, f0=%.3f THz, frac_in_passband=%.3e\n', ...
            f_spec_THz, f_center_THz, f0_diag_THz, frac_in_pass);
    end
else
    f_spec_THz = NaN;
    if verbose
        fprintf('[Filter DIAG] type=%s | IL=%.3f dB | no wavelength-selective passband.\n', ...
            filterType, getf(par, 'IL_dB', 0));
    end
end

if ~(isFlatLoss || isBypass) && isempty(center_locked_nm) && getf(par,'auto_align',true)
    if isfinite(f_spec_THz) && f_spec_THz > 0
        center_locked_nm = 299792.458 / f_spec_THz;
    else
        center_locked_nm = warmPar.center_nm;
    end
    center_locked_nm = min(max(center_locked_nm, 1200), 1800);
    par.center_nm = center_locked_nm;
    par.FWHM_nm = max(getf(par,'FWHM_nm', warmPar.FWHM_nm), warmPar.FWHM_nm);
    par.IL_dB = min(getf(par,'IL_dB', warmPar.IL_dB), warmPar.IL_dB);
    if verbose
        fprintf('[Filter AUTO:warm] center->%.2f nm (locked), FWHM->%.2f nm, IL->%.2f dB\n', ...
            par.center_nm, par.FWHM_nm, par.IL_dB);
    end
elseif ~isempty(center_locked_nm)
    par.center_nm = center_locked_nm;
    if verbose
        fprintf('[Filter RUN] using locked center %.2f nm\n', par.center_nm);
    end
end

U = spectral_filter_fun3(U, f0_THz, dt_ps, par);

E_before = total_energy_pJ(U_before, dt_ps);
E_after  = total_energy_pJ(U, dt_ps);
if ~isfinite(E_after) || E_after <= 0 || (E_before > 0 && E_after / E_before < 1e-6)
    U = U_before;
    if verbose
        fprintf('[Filter BYPASS] Filter would null energy (%.3e -> %.3e pJ). Bypass this round.\n', ...
            E_before, E_after);
    end
end
end
