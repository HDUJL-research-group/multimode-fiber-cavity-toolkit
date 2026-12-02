function [fiber, info] = load_fiber_from_folder(folder, num_modes_want)
%LOAD_FIBER_FROM_FOLDER Read coefficients for exactly the requested modes.
    validateattributes(num_modes_want, {'numeric'}, {'scalar', 'integer', 'positive'});
    assert(isfolder(folder), 'NPR:MissingFiberAssets', 'Folder not found: %s.', folder);

    betaFiles = dir(fullfile(folder, 'betas*.mat'));
    assert(numel(betaFiles) == 1, 'NPR:BetaFileCount', ...
        'Expected one betas*.mat in %s, found %d.', folder, numel(betaFiles));
    betaFile = fullfile(folder, betaFiles(1).name);
    dispersion = load(betaFile);
    assert(isfield(dispersion, 'betas') && isnumeric(dispersion.betas) && ...
        ismatrix(dispersion.betas) && size(dispersion.betas, 1) >= 2 && ...
        size(dispersion.betas, 2) >= num_modes_want, ...
        'NPR:InsufficientFiberModes', 'Expected at least %d beta columns in %s.', num_modes_want, betaFile);

    tensorFiles = dir(fullfile(folder, 'S_tensors_*modes*.mat'));
    tokens = regexp({tensorFiles.name}, '^S_tensors_(\d+)modes.*\.mat$', 'tokens', 'once');
    named = ~cellfun(@isempty, tokens);
    counts = cellfun(@(match) str2double(match{1}), tokens(named));
    candidates = tensorFiles(named);
    covers = find(counts >= num_modes_want);
    assert(~isempty(covers), 'NPR:InsufficientFiberModes', ...
        'No S_tensors_<N>modes*.mat for %d modes in %s.', num_modes_want, folder);
    [~, lowest] = min(counts(covers));
    tensorFile = fullfile(folder, candidates(covers(lowest)).name);
    overlap = load(tensorFile);
    if isfield(overlap, 'SR')
        tensor = overlap.SR;
    elseif isfield(overlap, 'S')
        tensor = overlap.S;
    else
        error('NPR:MissingOverlapTensor', 'Expected SR or S in %s.', tensorFile);
    end
    dimensions = arrayfun(@(index) size(tensor, index), 1:4);
    assert(isnumeric(tensor) && ndims(tensor) <= 4 && all(dimensions >= num_modes_want), ...
        'NPR:InsufficientFiberModes', 'All four tensor axes must support %d modes in %s.', ...
        num_modes_want, tensorFile);

    indices = 1:num_modes_want;
    fiber = struct('betas', dispersion.betas(:, indices), ...
        'SR', tensor(indices, indices, indices, indices));
    assert(all(isfinite(fiber.betas), 'all') && all(isfinite(fiber.SR), 'all'), ...
        'NPR:NonfiniteFiberAsset', 'Beta or tensor values are nonfinite in %s.', folder);
    if isfield(dispersion, 'f')
        fiber.f = dispersion.f;
    end

    info = struct('folder', folder, 'betasFile', betaFile, 'Sfile', tensorFile, ...
        'M_avail', min([size(dispersion.betas, 2), dimensions]), 'M_used', num_modes_want);
end
