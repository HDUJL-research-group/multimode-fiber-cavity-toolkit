function [lambda_m, absorption_m2, emission_m2, metadata] = load_cs_txt_local(filename)
%LOAD_CS_TXT_LOCAL Read a three-column cross-section table with explicit SI units.
%
%   [LAMBDA_M, ABSORPTION_M2, EMISSION_M2, METADATA] =
%   LOAD_CS_TXT_LOCAL(FILENAME) returns wavelength in metres and cross
%   sections in square metres. The cross-section tables shipped with
%   GMMNLSE store wavelength in metres, despite several historical callers
%   naming that column "lam_nm". This routine makes the unit contract
%   explicit and rejects ambiguous wavelength scales rather than silently
%   constructing a zero-gain model.
%
%   Supported wavelength columns are metres (roughly 1e-9--1e-3) and
%   nanometres (roughly 100--1e5). Cross sections are never extrapolated by
%   this loader; interpolation policy belongs to the caller.

arguments
    filename (1,:) char
end

if ~isfile(filename)
    error('load_cs_txt_local:FileNotFound', ...
        'Cross-section file not found: %s', filename);
end

raw = readmatrix(filename, 'FileType', 'text', 'Delimiter', ',');
if size(raw, 2) < 3
    error('load_cs_txt_local:InvalidTable', ...
        'Expected at least three numeric columns in: %s', filename);
end

raw = raw(:, 1:3);
valid = all(isfinite(raw), 2);
raw = raw(valid, :);
if size(raw, 1) < 2
    error('load_cs_txt_local:InsufficientData', ...
        'Fewer than two finite cross-section rows remain in: %s', filename);
end

lambda_raw = raw(:, 1);
if any(lambda_raw <= 0)
    error('load_cs_txt_local:InvalidWavelength', ...
        'Wavelengths must be positive in: %s', filename);
end

lambda_scale = median(lambda_raw);
if lambda_scale >= 1e-9 && lambda_scale <= 1e-3
    input_wavelength_unit = 'm';
    lambda_m = lambda_raw;
elseif lambda_scale >= 100 && lambda_scale <= 1e5
    input_wavelength_unit = 'nm';
    lambda_m = lambda_raw * 1e-9;
else
    error('load_cs_txt_local:AmbiguousWavelengthUnit', ...
        ['Cannot infer whether the wavelength column is in metres or ' ...
         'nanometres in %s (median value %.6g).'], filename, lambda_scale);
end

absorption_m2 = raw(:, 2);
emission_m2 = raw(:, 3);
if any(absorption_m2 < 0) || any(emission_m2 < 0)
    error('load_cs_txt_local:NegativeCrossSection', ...
        'Negative cross sections are not accepted in: %s', filename);
end

[lambda_m, order] = sort(lambda_m(:));
absorption_m2 = absorption_m2(order);
emission_m2 = emission_m2(order);
[lambda_m, unique_idx] = unique(lambda_m, 'stable');
absorption_m2 = absorption_m2(unique_idx);
emission_m2 = emission_m2(unique_idx);

if numel(lambda_m) < 2 || any(diff(lambda_m) <= 0)
    error('load_cs_txt_local:NonMonotonicWavelength', ...
        'Wavelength samples must be unique and strictly increasing: %s', filename);
end

metadata = struct();
metadata.filename = filename;
metadata.input_wavelength_unit = input_wavelength_unit;
metadata.output_wavelength_unit = 'm';
metadata.cross_section_unit = 'm^2';
metadata.num_samples = numel(lambda_m);
metadata.wavelength_range_m = [lambda_m(1), lambda_m(end)];
end
