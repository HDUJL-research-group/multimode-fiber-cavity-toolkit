function add_project_paths(paths)
%ADD_PROJECT_PATHS Add solver code. User-provided asset folders are data.
    engineFolders = {paths.algorithm, paths.helpers, paths.gain, paths.mm_soliton};
    for k = 1:numel(engineFolders)
        assert(isfolder(engineFolders{k}), 'Required folder not found: %s', engineFolders{k});
    end
    addpath(engineFolders{:}, '-begin');
end
