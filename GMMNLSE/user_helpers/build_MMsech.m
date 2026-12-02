function output = build_MMsech(tfwhm, time_window, total_energy, num_modes, N, varargin)
%BUILD_MMSECH Build a multimode temporally-sech pulse using the following parameters:
%
% Inputs:
%   tfwhm - full width at half maximum of pulse, in ps
%   time_window - width of entire time window, in ps
%   total_energy - total energy of the pulse in all modes, in nJ
%   num_modes - number of modes
%   N - number of time grid points
%
% Optional inputs (varargin):
%   frequency_shift - a cell with two elements:
%                    1st: Fourier Transform type: 'fft' or 'ifft' (default is 'ifft')
%                    2nd: the amount of shifted frequency (THz) (default is 0)
%   coeffs - the normalized complex amplitude coefficients of the different modes 
%           (default is equal across all modes)
%   t_center - temporal position of the pulse in the time window (default is 0)

% Handle optional inputs
numvarargs = length(varargin);
if numvarargs > 3
    error('build_MMsech:TooManyInputs', ...
        'Takes at most 3 optional inputs');
end

% Set defaults for optional inputs
optargs = {{'ifft', 0}, ones(1,num_modes)/sqrt(num_modes), 0};
optargs(1:numvarargs) = varargin;
[frequency_shift, coeffs, t_center] = optargs{:};

% Input validation
validateattributes(tfwhm, {'numeric'}, {'positive', 'scalar'}, 'build_MMsech', 'tfwhm');
validateattributes(time_window, {'numeric'}, {'positive', 'scalar'}, 'build_MMsech', 'time_window');
validateattributes(total_energy, {'numeric'}, {'positive', 'scalar'}, 'build_MMsech', 'total_energy');
validateattributes(num_modes, {'numeric'}, {'positive', 'integer', 'scalar'}, 'build_MMsech', 'num_modes');
validateattributes(N, {'numeric'}, {'positive', 'integer', 'scalar'}, 'build_MMsech', 'N');

% Normalize coefficients
if size(coeffs, 2) == 1
    coeffs = coeffs.';
end
if length(coeffs) ~= num_modes
    error('build_MMsech:InvalidCoeffs', ...
        'Length of coeffs must match num_modes');
end
coeffs = coeffs / sqrt(sum(abs(coeffs).^2)); % Normalization

% Time grid and sech pulse parameters
t0 = tfwhm / (2*acosh(1 + sqrt(2))); % ps; acosh(1 + sqrt(2)) ≈ 1.7627
dt = time_window / N; % Time step size
t = (-N/2:N/2-1)' * dt; % Time array (ps)

% Construct the sech time profile (W^0.5)
time_profile = sqrt(total_energy / (2 * t0) * 10^3) ...
               * sech((t - t_center) / t0);

% Apply the frequency shift if specified
if iscell(frequency_shift) && length(frequency_shift) == 2
    switch lower(frequency_shift{1})
        case 'ifft'
            time_profile = time_profile .* exp(-1i * (2 * pi * frequency_shift{2}) .* t);
        case 'fft'
            time_profile = time_profile .* exp(1i * (2 * pi * frequency_shift{2}) .* t);
        otherwise
            error('build_MMsech:frequency_shiftError', ...
                  'The type of the Fourier Transform can only be ''ifft'' or ''fft''.');
    end
end

% Initialize output field matrix
field = zeros(N, num_modes);

% Apply the time profile to each mode using the coefficients
for mode = 1:num_modes
    field(:,mode) = coeffs(mode) * time_profile;
end

% Verify energy conservation
total_field_energy = sum(sum(abs(field).^2)) * dt;
energy_error = abs(total_field_energy - total_energy*1e3)/total_energy/1e3;
if energy_error > 1e-10
    warning('build_MMsech:EnergyError', ...
        'Energy error of %.2e detected. Applying correction.', energy_error);
    field = field * sqrt(total_energy*1e3/total_field_energy);
end

% Output the struct
output = struct('fields', field, 'dt', dt);

% Add additional information to output structure
output.t0 = t0;
output.time_grid = t;
output.mode_weights = coeffs;
output.total_energy = total_energy;

end