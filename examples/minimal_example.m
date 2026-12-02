function results = minimal_example(modeCount)
%MINIMAL_EXAMPLE Run two CPU round trips using synthetic fiber data.
% From the toolkit root: addpath('examples'); results = minimal_example();
% Use minimal_example(3) to retain three modes instead of two.
% The analytic inputs demonstrate the API and do not model a specific fiber.

    if nargin < 1
        modeCount = 2;
    end
    validateattributes(modeCount, {'numeric'}, {'scalar', 'integer', '>=', 2, '<=', 3});

    inputDir = tempname;
    mkdir(inputDir);
    cleanup = onCleanup(@() rmdir(inputDir, 's'));
    eydfDir = fullfile(inputDir, 'gain_fiber');
    grinDir = fullfile(inputDir, 'passive_fiber');
    write_synthetic_fiber(eydfDir, modeCount, 2.8, 0.06);
    write_synthetic_fiber(grinDir, modeCount, 3.5, 0.12);

    % Cross-section columns are wavelength in nm, absorption and emission in m^2.
    erFile = fullfile(inputDir, 'synthetic_er.csv');
    erNm = (1450:5:1680).';
    writematrix([erNm, 4e-25 * exp(-((erNm - 1530) / 32).^2), ...
        5e-25 * exp(-((erNm - 1550) / 39).^2)], erFile);
    ybFile = fullfile(inputDir, 'synthetic_yb.csv');
    ybNm = (880:5:1050).';
    writematrix([ybNm, 2e-24 * exp(-((ybNm - 975) / 27).^2), ...
        1e-24 * exp(-((ybNm - 985) / 37).^2)], ybFile);

    % Use the fundamental mode of the synthetic gain fiber for the SMF return.
    cfg = npr_cavity_config(eydfDir, grinDir, eydfDir, erFile, ybFile);
    cfg.num_modes = modeCount;
    cfg.fiber.eydf_length_m = 0.12;
    cfg.fiber.grin_length_m = 0.16;
    cfg.fiber.smf_length_m = 0.10;
    cfg.grid.num_samples = 256;
    cfg.grid.time_window_ps = 32;
    cfg.runtime.round_trips = 2;
    cfg.runtime.output_snapshot_stride = 1;
    cfg.gain.copump_power_W = 3;
    cfg.smf.reinjection_offset_um = [1, 1];
    cfg.seed.energy_nJ = 0.08;
    cfg.seed.fwhm_ps = 2;
    results = run_npr_cavity(cfg);

    fprintf('Completed %d round trips. Final output field size %d x %d.\n', ...
        results.rounds_completed, size(results.U_OC_final, 1), size(results.U_OC_final, 2));
    fprintf('Output energies (pJ) %s\n', mat2str(results.EportLog_pJ(:).', 4));
    fprintf('Final modal energy fractions %s\n', mat2str(results.FracLog(end, :), 4));
    fprintf('Final field residual %.4g and spectral drift %.4g.\n', ...
        results.FixRes(end), results.Dspec(end));
end

function write_synthetic_fiber(folder, modeCount, widthUm, delayPsPerM)
    mkdir(folder);
    x = linspace(-12, 12, 31);
    dx = x(2) - x(1);
    [X, Y] = meshgrid(x);
    envelope = exp(-(X.^2 + Y.^2) / (2 * widthUm^2));
    profiles = cat(3, envelope, X .* envelope, Y .* envelope);
    profiles = profiles(:, :, 1:modeCount);
    for k = 1:modeCount
        phi = profiles(:, :, k);
        phi = phi / (norm(phi, 'fro') * dx);
        profiles(:, :, k) = phi;
        save(fullfile(folder, sprintf('mode%dwavelength15500.mat', k)), 'x', 'phi');
    end

    % Polynomial dispersion coefficients use ps^n/m and the overlap uses m^-2.
    betas = [zeros(1, modeCount); delayPsPerM * (0:modeCount-1); ...
        -0.02 * ones(1, modeCount)];
    save(fullfile(folder, 'betas.mat'), 'betas');
    SR = zeros(modeCount, modeCount, modeCount, modeCount);
    for a = 1:modeCount
        for b = 1:modeCount
            for c = 1:modeCount
                for d = 1:modeCount
                    product = profiles(:, :, a) .* profiles(:, :, b) .* ...
                        profiles(:, :, c) .* profiles(:, :, d);
                    SR(a, b, c, d) = 1e12 * dx^2 * sum(product, 'all');
                end
            end
        end
    end
    save(fullfile(folder, sprintf('S_tensors_%dmodes.mat', modeCount)), 'SR');
end
