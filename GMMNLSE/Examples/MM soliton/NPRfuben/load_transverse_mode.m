function [x_um, phi] = load_transverse_mode(folder, modeIndex)
%LOAD_TRANSVERSE_MODE Read one mode on a square, uniform transverse grid.
    pattern = sprintf('mode%dwavelength*.mat', modeIndex);
    matches = dir(fullfile(folder, pattern));
    assert(numel(matches) == 1, 'NPR:ModeProfileCount', ...
        'Expected one %s in %s, found %d.', pattern, folder, numel(matches));
    filename = fullfile(folder, matches(1).name);
    data = load(filename, 'x', 'phi');
    assert(isfield(data, 'x') && isfield(data, 'phi') && ...
        isnumeric(data.x) && isreal(data.x) && ismatrix(data.x) && isnumeric(data.phi), ...
        'NPR:InvalidModeProfile', 'Expected numeric x and phi in %s.', filename);
    if isvector(data.x)
        x_um = double(data.x(:)).';
    else
        x_um = double(data.x(1, :));
    end
    phi = double(data.phi);
    n = numel(x_um);
    assert(n >= 3 && all(isfinite(x_um)) && ...
        isequal(size(phi), [n n]) && all(isfinite(phi), 'all') && any(phi(:) ~= 0), ...
        'NPR:InvalidModeProfile', 'Invalid coordinate or profile dimensions in %s.', filename);

    if x_um(2) < x_um(1)
        x_um = fliplr(x_um);
        phi = flip(flip(phi, 1), 2);
    end
    step = diff(x_um);
    dx = median(step);
    assert(dx > 0 && all(step > 0) && max(abs(step - dx)) <= max(1e-9, 1e-6 * dx), ...
        'NPR:InvalidModeGrid', 'x must be strictly monotonic and uniformly spaced in %s.', filename);
end
