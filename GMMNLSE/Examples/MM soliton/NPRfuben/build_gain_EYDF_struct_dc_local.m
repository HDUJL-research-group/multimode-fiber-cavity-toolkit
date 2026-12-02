function gain = build_gain_EYDF_struct_dc_local(fiber_folder, cs_folder, Nt, dt_ps, f0_THz, M, varargin)
%BUILD_GAIN_EYDF_STRUCT_DC_LOCAL Build an EYDF gain structure with explicit units.
%
% Two model variants are supported:
%   legacy           - corrected version of the historical single-population
%                      model.  User-supplied ion density is retained.
%   xph_effective_v1 - effective Er/Yb model constrained by the XPH
%                      datasheet absorptions at 1530 nm and 915 nm.
%
% xph_effective_v1 intentionally collapses Er/Yb energy transfer into one
% effective upper-state population.  It is suitable for calibrated cavity
% studies, but it is not a coupled Er/Yb population or photodarkening model.

ip = inputParser;
ip.FunctionName = mfilename;
ip.addParameter('pump_wavelength_nm', 976, @is_positive_scalar_local);
ip.addParameter('copump_power_mW', 1500, @is_nonnegative_scalar_local);
ip.addParameter('counterpump_power_mW', 0, @is_nonnegative_scalar_local);
ip.addParameter('N_total_um3', 8e6, @is_positive_scalar_local);
ip.addParameter('tau_s', 8e-3, @is_positive_scalar_local);
ip.addParameter('t_rep_s', 50e-9, @is_positive_scalar_local);
ip.addParameter('include_ASE', false, @(x) isscalar(x));
ip.addParameter('ase_spatial_modes', M, @is_positive_scalar_local);
ip.addParameter('model_variant', 'legacy', @(x) ischar(x) || isstring(x));
ip.addParameter('core_absorption_1530_dB_per_m', 100, @is_positive_scalar_local);
ip.addParameter('core_absorption_1530_tolerance_dB_per_m', 20, @is_nonnegative_scalar_local);
ip.addParameter('cladding_absorption_915_dB_per_m', 2.90, @is_positive_scalar_local);
ip.addParameter('cladding_absorption_915_tolerance_dB_per_m', 0.60, @is_nonnegative_scalar_local);
ip.addParameter('pump_fill_factor', 1.0, @is_positive_scalar_local);
ip.addParameter('pump_to_er_transfer_efficiency', 1.0, @is_positive_scalar_local);
ip.addParameter('core_diameter_um', 10.0, @is_positive_scalar_local);
ip.addParameter('cladding_diameter_um', 125.0, @is_positive_scalar_local);
ip.addParameter('er_cross_section_file', '', @is_text_scalar_local);
ip.addParameter('yb_cross_section_file', '', @is_text_scalar_local);
ip.parse(varargin{:});
P = ip.Results;

validateattributes(Nt, {'numeric'}, {'scalar','integer','positive'}, mfilename, 'Nt');
validateattributes(dt_ps, {'numeric'}, {'scalar','real','finite','positive'}, mfilename, 'dt_ps');
validateattributes(f0_THz, {'numeric'}, {'scalar','real','finite','positive'}, mfilename, 'f0_THz');
validateattributes(M, {'numeric'}, {'scalar','integer','positive'}, mfilename, 'M');
if P.pump_fill_factor > 1
    error('build_gain_EYDF_struct_dc_local:PumpFillFactor', ...
        'pump_fill_factor must be in the interval (0, 1].');
end
if P.pump_to_er_transfer_efficiency > 1
    error('build_gain_EYDF_struct_dc_local:PumpTransferEfficiency', ...
        'pump_to_er_transfer_efficiency must be in (0, 1].');
end
if P.core_diameter_um >= P.cladding_diameter_um
    error('build_gain_EYDF_struct_dc_local:FiberGeometry', ...
        'core_diameter_um must be smaller than cladding_diameter_um.');
end

variant = normalize_variant_local(P.model_variant);
if ~strcmp(variant,'xph_effective_v1') && ...
        P.pump_to_er_transfer_efficiency~=1
    error('build_gain_EYDF_struct_dc_local:PumpTransferEfficiency', ...
        'A non-unit pump transfer efficiency is only defined for xph_effective_v1.');
end
[modeProfiles, x_um, dx_um] = load_normalized_modes_local(fiber_folder, M);
[X, Y] = meshgrid(x_um, x_um);
coreMask = double(hypot(X, Y) <= P.core_diameter_um/2);
Aclad_um2 = pi * (P.cladding_diameter_um/2)^2;

% Signal overlap is F_m*conj(F_n), with modes normalized so that
% integral |F_m|^2 dA = 1.  No extra division by core area is permitted.
Nx = numel(x_um);
overlapSignal = complex(zeros(Nx, Nx, M, M));
for m = 1:M
    for n = 1:M
        overlapSignal(:,:,m,n) = modeProfiles(:,:,m) .* conj(modeProfiles(:,:,n));
    end
end
% The cladding pump is incoherent and represented by uniform irradiance.
% The datasheet calibration refers to the nominal fully filled cladding;
% pump_fill_factor is applied afterwards so it remains a physical control.
overlapPumpReference = (1 / Aclad_um2) .* coreMask;
overlapPump = P.pump_fill_factor .* overlapPumpReference;

df_THz = 1/(Nt*dt_ps);
f_THz = ifftshift((-Nt/2):(Nt/2-1)).' * df_THz + f0_THz;
lambdaSignal_m = (299792.458 ./ f_THz) * 1e-9;

erFile = resolve_cross_section_path_local(P.er_cross_section_file, cs_folder, 'er');
ybFile = resolve_cross_section_path_local(P.yb_cross_section_file, cs_folder, 'yb');
[lambdaEr_m, erAbs_m2, erEm_m2, erMeta] = load_cs_txt_local(erFile);
[lambdaYb_m, ybAbs_m2, ybEm_m2, ybMeta] = load_cs_txt_local(ybFile);

signalAbs_um2 = 1e12 .* interp_zero_outside_local( ...
    lambdaEr_m, erAbs_m2, lambdaSignal_m);
signalEm_um2 = 1e12 .* interp_zero_outside_local( ...
    lambdaEr_m, erEm_m2, lambdaSignal_m);
sigmaEr1530_um2 = 1e12 .* interp_required_local( ...
    lambdaEr_m, erAbs_m2, 1530e-9, 'Er absorption at 1530 nm');

unitDensityMask = coreMask;
unitFmFnN = integrate_overlap_density_local(overlapSignal, unitDensityMask, dx_um, M);
lp01CoreFraction = real(unitFmFnN(1,1,1,1));
if ~(isfinite(lp01CoreFraction) && lp01CoreFraction > 0)
    error('build_gain_EYDF_struct_dc_local:ZeroCoreOverlap', ...
        'The first signal mode has zero overlap with the doped core.');
end

switch variant
    case 'xph_effective_v1'
        alpha1530_Np_m = P.core_absorption_1530_dB_per_m * log(10)/10;
        density_um3 = alpha1530_Np_m / ...
            (lp01CoreFraction * sigmaEr1530_um2 * 1e6);
    otherwise
        density_um3 = P.N_total_um3;
end

Ntotal = density_um3 .* coreMask;
FmFnN = integrate_overlap_density_local(overlapSignal, Ntotal, dx_um, M);
GammaN = integrate2_local(overlapPump .* Ntotal, dx_um);
GammaNReference = integrate2_local(overlapPumpReference .* Ntotal, dx_um);
if ~(isfinite(GammaN) && GammaN > 0)
    error('build_gain_EYDF_struct_dc_local:ZeroPumpOverlap', ...
        'The pump has zero overlap with the doped core.');
end

pumpQuery_m = P.pump_wavelength_nm * 1e-9;
rawPumpAbs_um2 = 1e12 .* interp_required_local( ...
    lambdaYb_m, ybAbs_m2, pumpQuery_m, 'Yb absorption at the pump wavelength');
rawPumpEm_um2 = 1e12 .* interp_required_local( ...
    lambdaYb_m, ybEm_m2, pumpQuery_m, 'Yb emission at the pump wavelength');

calibration = struct();
calibration.applied = strcmp(variant, 'xph_effective_v1');
if calibration.applied
    calibration.method = 'LP01 core overlap plus effective cladding-pump spectral scaling';
else
    calibration.method = 'none; supplied legacy density with corrected units and overlaps';
end
calibration.signal_anchor_nm = 1530;
calibration.signal_target_dB_per_m = P.core_absorption_1530_dB_per_m;
calibration.signal_tolerance_dB_per_m = P.core_absorption_1530_tolerance_dB_per_m;
calibration.lp01_core_power_fraction = lp01CoreFraction;
calibration.er_absorption_cross_section_1530_um2 = sigmaEr1530_um2;
calibration.requested_N_total_um3 = P.N_total_um3;
calibration.effective_N_total_um3 = density_um3;

if strcmp(variant, 'xph_effective_v1')
    rawYb915_um2 = 1e12 .* interp_required_local( ...
        lambdaYb_m, ybAbs_m2, 915e-9, 'Yb absorption at 915 nm');
    validateattributes(rawYb915_um2, {'numeric'}, ...
        {'scalar','real','finite','positive'}, mfilename, ...
        'Yb absorption cross section at 915 nm');
    alpha915_Np_m = P.cladding_absorption_915_dB_per_m * log(10)/10;
    sigmaPump915Eff_um2 = alpha915_Np_m / (GammaNReference * 1e6);
    ybAbsorptionRatio = rawPumpAbs_um2 / rawYb915_um2;
    pumpAbs_um2 = sigmaPump915Eff_um2 * ybAbsorptionRatio;
    % Energy transfer from Yb to Er is collapsed into an effective pump
    % absorption channel; pump stimulated emission is therefore omitted.
    pumpEm_um2 = 0;

    calibration.pump_anchor_nm = 915;
    calibration.pump_target_dB_per_m = P.cladding_absorption_915_dB_per_m;
    calibration.pump_tolerance_dB_per_m = P.cladding_absorption_915_tolerance_dB_per_m;
    calibration.reference_pump_fill_factor = 1.0;
    calibration.applied_pump_fill_factor = P.pump_fill_factor;
    calibration.pump_to_er_transfer_efficiency = ...
        P.pump_to_er_transfer_efficiency;
    calibration.pump_transfer_note = [ ...
        'Conditional one-population sensitivity: eta scales only the ' ...
        'effective Er-like excitation rate. It does not scale the calibrated ' ...
        'pump absorption cross section or pump power directly and is not a ' ...
        'measured microscopic Yb-to-Er transfer efficiency.'];
    calibration.effective_pump_cross_section_915_um2 = sigmaPump915Eff_um2;
    calibration.yb_absorption_ratio_pump_to_915 = ybAbsorptionRatio;
    calibration.raw_yb_absorption_pump_um2 = rawPumpAbs_um2;
    calibration.raw_yb_emission_pump_um2 = rawPumpEm_um2;
else
    pumpAbs_um2 = rawPumpAbs_um2;
    pumpEm_um2 = rawPumpEm_um2;
    calibration.pump_anchor_nm = NaN;
    calibration.pump_target_dB_per_m = NaN;
    calibration.pump_tolerance_dB_per_m = NaN;
    calibration.effective_pump_cross_section_915_um2 = NaN;
    calibration.yb_absorption_ratio_pump_to_915 = NaN;
    calibration.raw_yb_absorption_pump_um2 = rawPumpAbs_um2;
    calibration.raw_yb_emission_pump_um2 = rawPumpEm_um2;
end

calibration.signal_reproduced_dB_per_m = ...
    real(FmFnN(1,1,1,1)) * sigmaEr1530_um2 * 1e6 * 10/log(10);
if strcmp(variant, 'xph_effective_v1')
    calibration.pump_reference_reproduced_915_dB_per_m = ...
        GammaNReference * calibration.effective_pump_cross_section_915_um2 * 1e6 * 10/log(10);
    calibration.pump_reproduced_915_dB_per_m = ...
        GammaN * calibration.effective_pump_cross_section_915_um2 * 1e6 * 10/log(10);
else
    calibration.pump_reference_reproduced_915_dB_per_m = NaN;
    calibration.pump_reproduced_915_dB_per_m = NaN;
end
calibration.pump_predicted_at_selected_wavelength_dB_per_m = ...
    GammaN * pumpAbs_um2 * 1e6 * 10/log(10);

crossSections = struct( ...
    'absorption', reshape(signalAbs_um2, 1,1,1,1,[]), ...
    'emission', reshape(signalEm_um2, 1,1,1,1,[]));
crossSectionsPump = struct('absorption', pumpAbs_um2, 'emission', pumpEm_um2);

if strcmp(variant, 'xph_effective_v1')
    pumpModel = 'incoherent cladding pump with effective Er/Yb transfer';
    pumpModelNote = ['Uniform inner-cladding irradiance is used.  The 915-nm ' ...
        'cladding absorption fixes an effective pump cross section and the ' ...
        'Yb table supplies only its wavelength ratio.'];
    datasheetConstraints = {'core absorption near 1530 nm', ...
        'cladding absorption at 915 nm'};
    scopeNote = ['Effective cavity model constrained by nominal datasheet absorption. ' ...
        'It must not be described as a full microscopic Er/Yb model.'];
else
    pumpModel = 'legacy incoherent cladding pump';
    pumpModelNote = ['Corrected legacy route using the repository Yb cross sections ' ...
        'with explicit metre-to-nanometre conversion.'];
    datasheetConstraints = {};
    scopeNote = ['Corrected legacy single-population model.  No XPH datasheet ' ...
        'absorption constraint is applied.'];
end

gain = struct();
gain.model = model_name_local(variant);
gain.model_variant = variant;
gain.mode_profile_dx = dx_um;
gain.core_diameter = P.core_diameter_um;
gain.cladding_diameter = P.cladding_diameter_um;
gain.N_total = Ntotal;
gain.N_total_peak_um3 = density_um3;
gain.tau = P.tau_s;
gain.t_rep = P.t_rep_s;
gain.include_ASE = logical(P.include_ASE);
gain.ignore_ASE = ~gain.include_ASE;
gain.sponASE_spatial_modes = max(M, round(P.ase_spatial_modes));
gain.pump_wavelength = P.pump_wavelength_nm;
gain.pump_wavelength_nm = P.pump_wavelength_nm;
gain.copump_power = P.copump_power_mW / 1e3;
gain.counterpump_power = P.counterpump_power_mW / 1e3;
gain.pump = struct( ...
    'wavelength_nm', P.pump_wavelength_nm, ...
    'wavelength', P.pump_wavelength_nm * 1e-9, ...
    'lambda_nm', P.pump_wavelength_nm, ...
    'forward_power', gain.copump_power, ...
    'backward_power', gain.counterpump_power);
gain.pump_model = pumpModel;
gain.pump_model_note = pumpModelNote;
gain.pump_to_er_transfer_efficiency = P.pump_to_er_transfer_efficiency;
gain.overlap_factor = struct( ...
    'signal', overlapSignal, ...
    'pump', overlapPump, ...
    'pump_forward', overlapPump, ...
    'pump_backward', overlapPump, ...
    'pump_forward_absorption', overlapPump, ...
    'pump_backward_absorption', overlapPump);
gain.FmFnN = FmFnN;
gain.GammaN = GammaN;
gain.cross_sections = crossSections;
gain.cross_sections_pump = crossSectionsPump;
gain.calibration = calibration;
gain.provenance = struct( ...
    'fiber_product', 'MM-EYDF-10/125-XPH', ...
    'datasheet_document', 'MM-EYDF-10125-XPH.pdf', ...
    'datasheet_constraints', {datasheetConstraints}, ...
    'er_cross_section_file', erMeta.filename, ...
    'yb_cross_section_file', ybMeta.filename, ...
    'wavelength_unit', 'm internally; nm only at public pump interface', ...
    'cross_section_unit_solver', 'um^2', ...
    'density_unit_solver', '1/um^3');
gain.physics_scope = struct( ...
    'single_effective_population', true, ...
    'coupled_Er_Yb_populations', false, ...
    'pump_depletion', true, ...
    'ASE_optional', true, ...
    'photodarkening', false, ...
    'note', scopeNote);
gain.memory_limit = 2e9;
gain.reuse_data = false;
gain.saved_data = [];
gain.linear_oscillator = false;
gain.max_iterations = 8;
gain.tol = 1e-3;
gain.verbose = true;
end

function filename = resolve_cross_section_path_local(filename, folder, ion)
filename = char(filename);
assert(~isempty(filename), 'NPR:MissingCrossSection', ...
    'Supply cfg.gain.%s_cross_section_file.', ion);
if ~isfile(filename)
    filename = fullfile(folder, filename);
end
assert(isfile(filename), 'NPR:MissingCrossSection', ...
    'Cross-section table not found: %s', filename);
end

function yes = is_text_scalar_local(value)
yes = (ischar(value) && (isrow(value) || isempty(value))) || ...
    (isstring(value) && isscalar(value) && ~ismissing(value));
end

function variant = normalize_variant_local(value)
variant = lower(strtrim(char(string(value))));
switch variant
    case {'legacy','legacy_corrected','legacy_rate_eqn','legacy_frozen'}
        variant = 'legacy';
    case {'xph','xph_effective','xph_effective_v1'}
        variant = 'xph_effective_v1';
    otherwise
        error('build_gain_EYDF_struct_dc_local:UnknownModelVariant', ...
            'Unknown model_variant "%s".', variant);
end
end

function name = model_name_local(variant)
if strcmp(variant, 'xph_effective_v1')
    name = 'xph_effective';
else
    name = 'legacy_rate_eqn';
end
end

function [profiles, x_um, dx_um] = load_normalized_modes_local(fiberFolder, M)
[x_um, phi] = load_transverse_mode(fiberFolder, 1);
Nx = numel(x_um);
dx_um = median(diff(x_um));

profiles = complex(zeros(Nx, Nx, M));
for m = 1:M
    if m > 1
        [xMode, phi] = load_transverse_mode(fiberFolder, m);
        assert(numel(xMode) == Nx && max(abs(xMode - x_um)) < 1e-9, ...
            'NPR:InconsistentModeGrid', 'Mode grids are inconsistent in %s.', fiberFolder);
    end
    normPhi = sqrt(sum(abs(phi(:)).^2) * dx_um^2);
    if ~(isfinite(normPhi) && normPhi > 0)
        error('build_gain_EYDF_struct_dc_local:InvalidModeNorm', ...
            'Mode %d has an invalid spatial norm.', m);
    end
    profiles(:,:,m) = phi ./ normPhi;
end
end

function FmFnN = integrate_overlap_density_local(overlap, density, dx, M)
FmFnN = complex(zeros(1,1,M,M));
for m = 1:M
    for n = 1:M
        FmFnN(1,1,m,n) = integrate2_local(overlap(:,:,m,n) .* density, dx);
    end
end
end

function value = integrate2_local(array, dx)
value = trapz(trapz(array, 1), 2) * dx^2;
value = value(1);
end

function values = interp_zero_outside_local(lambda_m, data, query_m)
values = zeros(size(query_m));
valid = isfinite(query_m) & query_m >= lambda_m(1) & query_m <= lambda_m(end);
if any(valid(:))
    values(valid) = interp1(lambda_m, data, query_m(valid), 'linear');
end
values = max(real(values), 0);
end

function value = interp_required_local(lambda_m, data, query_m, label)
if ~(isscalar(query_m) && isfinite(query_m) && ...
        query_m >= lambda_m(1) && query_m <= lambda_m(end))
    error('build_gain_EYDF_struct_dc_local:CrossSectionOutOfRange', ...
        '%s lies outside the source table range [%.1f, %.1f] nm.', ...
        label, lambda_m(1)*1e9, lambda_m(end)*1e9);
end
value = interp1(lambda_m, data, query_m, 'linear');
value = max(real(value), 0);
end

function tf = is_positive_scalar_local(value)
tf = isnumeric(value) && isscalar(value) && isreal(value) && ...
    isfinite(value) && value > 0;
end

function tf = is_nonnegative_scalar_local(value)
tf = isnumeric(value) && isscalar(value) && isreal(value) && ...
    isfinite(value) && value >= 0;
end
