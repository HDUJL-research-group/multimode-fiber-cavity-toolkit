function paths = resolve_project_paths_from_cfg(userCfg, thisFile)
%RESOLVE_PROJECT_PATHS_FROM_CFG Use the packaged solver and explicit assets.

    paths = struct();
    if isfield(userCfg, 'paths') && isstruct(userCfg.paths)
        paths = userCfg.paths;
    end

    paths.mm_soliton = fileparts(thisFile);
    paths.root = fileparts(fileparts(fileparts(paths.mm_soliton)));
    paths.algorithm = fullfile(paths.root, 'GMMNLSE algorithm');
    paths.helpers = fullfile(paths.root, 'user_helpers');
    paths.gain = fullfile(paths.root, 'Gain_rate_eqn');

    for name = ["eydf_folder", "grin_folder"]
        assert(isfield(paths, name) && isfolder(paths.(name)), ...
            'NPR:MissingFiberAssets', 'Supply a valid cfg.paths.%s.', name);
    end
    if isfield(paths, 'smf_folder') && strlength(string(paths.smf_folder)) > 0
        assert(isfolder(paths.smf_folder), 'NPR:MissingFiberAssets', ...
            'Invalid cfg.paths.smf_folder.');
    end
    if ~isfield(paths, 'cross_sections_folder') || isempty(paths.cross_sections_folder)
        paths.cross_sections_folder = pwd;
    end
end
