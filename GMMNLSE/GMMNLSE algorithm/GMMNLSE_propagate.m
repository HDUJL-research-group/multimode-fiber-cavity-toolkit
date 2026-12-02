function foutput = GMMNLSE_propagate(fiber, initial_condition, sim, gain_rate_eqn)
%GMMNLSE_PROPAGATE Unified dispatch for adaptive / non-adaptive propagation.
%
% 修复点：
%   1) 输入净化
%   2) gain_rate_eqn 默认字段标准化
%   3) 强制 heartbeat
%   4) fresh gpuArray 活性检测

    verbose = local_verbose(sim);
    if verbose
        fprintf('[GP] enter | file=%s\n', mfilename('fullpath'));
        drawnow;
    end

    initial_condition = local_prepare_initial_condition(initial_condition, sim);

    if verbose
        fprintf('[GP] input ready | gain_model=%d | gpu=%d | class(fields)=%s | has_fields_cpu=%d | dt=%.3e\n', ...
            sim.gain_model, logical(sim.gpu_yes), class(initial_condition.fields), ...
            isfield(initial_condition,'fields_cpu') && ~isempty(initial_condition.fields_cpu), ...
            double(initial_condition.dt));
        drawnow;
    end

    if ispc
        sep_char = '\';
    else
        sep_char = '/';
    end

    current_path = mfilename('fullpath');
    sep_pos = strfind(current_path, sep_char);
    upper_folder = current_path(1:sep_pos(end-1));
    sim.cuda_dir_path = [upper_folder 'cuda'];

    has_rmc = isfield(sim,'rmc') && isfield(sim.rmc,'model') && logical(sim.rmc.model);
    if has_rmc
        if ~isfield(sim.rmc,'matrices') || size(sim.rmc.matrices,1) == 1
            sim.rmc.model = false;
            has_rmc = false;
        else
            addpath([upper_folder 'Random_Mode_Coupling/'], ...
                    [upper_folder 'Random_Mode_Coupling/GMMNLSE algorithm/'], ...
                    [upper_folder 'Random_Mode_Coupling/expm/']);
        end
    end

    if ~isfield(sim,'gain_model') || ~ismember(sim.gain_model,[0,1,2])
        error('GMMNLSE_propagate:gain_modelError', ...
              '"sim.gain_model" must be 0, 1, or 2.');
    end

    use_adaptive = true;
    allow_adaptive_rk4ip = isfield(sim,'allow_adaptive_rk4ip') && ...
        ~isempty(sim.allow_adaptive_rk4ip) && logical(sim.allow_adaptive_rk4ip);

    if sim.gain_model == 2
        gain_rate_eqn = local_normalize_gain_rate_eqn(gain_rate_eqn);

        if gain_rate_eqn.include_ASE || gain_rate_eqn.reuse_data || gain_rate_eqn.linear_oscillator
            use_adaptive = false;
        end
    else
        gain_rate_eqn = [];
    end

    if has_rmc
        use_adaptive = false;
    end
    if isfield(sim,'force_no_adaptive') && sim.force_no_adaptive
        use_adaptive = false;
    end
    if isfield(sim,'step_method') && any(strcmpi(sim.step_method, {'RK4IP','SSFM'})) && ...
            ~allow_adaptive_rk4ip
        use_adaptive = false;
    end

    rmc_str = tern(has_rmc,'_rmc','');
    if use_adaptive
        candidates = {['GMMNLSE_propagate_with_adaptive' rmc_str], ...
                      ['GMMNLSE_propagate_adaptive'      rmc_str]};
    else
        candidates = {['GMMNLSE_propagate_without_adaptive' rmc_str], ...
                      ['GMMNLSE_propagate_no_adaptive'      rmc_str]};
    end

    chosen = '';
    for i = 1:numel(candidates)
        if exist(candidates{i}, 'file') ~= 0
            chosen = candidates{i};
            break;
        end
    end

    if isempty(chosen)
        error('GMMNLSE_propagate:ImplementationMissing', ...
            ['Cannot locate propagation function on path:\n  %s\n' ...
             'Please ensure "GMMNLSE algorithm" folder is on MATLAB path.'], ...
             local_strjoin(candidates,'  or  '));
    end

    if verbose
        fprintf('[GP] dispatch -> %s\n', chosen);
        drawnow;
    end

    if contains(lower(chosen), 'with_adaptive') && isfield(sim,'gpu_yes') && sim.gpu_yes
        try
            g = gpuDevice;
            sim.gpuDevice = struct('Index', g.Index, 'Device', g);
            if verbose
                fprintf('[GP] gpu ready | name=%s | index=%d\n', g.Name, g.Index);
                drawnow;
            end
        catch ME
            if verbose
                fprintf('[GP] gpuDevice failed -> fallback CPU | %s\n', ME.message);
                drawnow;
            end
            sim.gpu_yes = false;
            if isfield(sim,'gpuDevice')
                sim = rmfield(sim,'gpuDevice');
            end
        end
    end

    if verbose
        fprintf('[GP] before child call\n');
        drawnow;
    end

    tChild = tic;
    fhandle = str2func(chosen);
    foutput = fhandle(fiber, initial_condition, sim, gain_rate_eqn);
    if verbose
        fprintf('[GP] child returned | dt=%.2fs\n', toc(tChild));
        drawnow;
    end
end

function initial_condition = local_prepare_initial_condition(initial_condition, sim)
% fields_cpu 是可信状态源；fields 是当前传播副本

    if ~isfield(initial_condition, 'dt') || isempty(initial_condition.dt)
        error('GMMNLSE_propagate:MissingDt', 'initial_condition.dt is missing.');
    end
    initial_condition.dt = double(initial_condition.dt);

    if isfield(initial_condition, 'fields_cpu') && ~isempty(initial_condition.fields_cpu)
        src = initial_condition.fields_cpu;

        if isa(src, 'gpuArray')
            src = gather(src);
        end

        src = local_cast_like_precision(src, sim);
    else
        if ~isfield(initial_condition, 'fields') || isempty(initial_condition.fields)
            error('GMMNLSE_propagate:MissingFields', ...
                'initial_condition.fields is missing and no fields_cpu is available.');
        end

        src = initial_condition.fields;

        if isa(src, 'gpuArray')
            try
                src = gather(src);
            catch
                error(['GMMNLSE_propagate 检测到失效的 gpuArray，且没有可靠的 CPU mirror 可回退。', ...
                       '请确认 el_propagate_grin.m / propagate_segment.m 已同步 fields_cpu。']);
            end
        end

        src = local_cast_like_precision(src, sim);
    end

    initial_condition.fields_cpu = src;

    if isfield(sim,'gpu_yes') && sim.gpu_yes
        try
            X = gpuArray(src);
            probe = X(1); %#ok<NASGU>
            initial_condition.fields = X;
        catch
            error(['GMMNLSE_propagate 在 fresh gpuArray 活性检查时失败。', ...
                   '这通常表示当前设备上下文不稳定，或上游仍在传递失效 GPU 状态。']);
        end
    else
        initial_condition.fields = src;
    end
end

function gain_rate_eqn = local_normalize_gain_rate_eqn(gain_rate_eqn)
    if nargin < 1 || isempty(gain_rate_eqn) || ~isstruct(gain_rate_eqn)
        gain_rate_eqn = struct();
    end

    defaults = struct( ...
        'include_ASE', false, ...
        'reuse_data', false, ...
        'linear_oscillator', false, ...
        'export_N2', false, ...
        'export_power', false, ...
        'save_data', false, ...
        'saved_data', [], ...
        'copump_power', 0, ...
        'counterpump_power', 0);

    f = fieldnames(defaults);
    for k = 1:numel(f)
        if ~isfield(gain_rate_eqn, f{k}) || isempty(gain_rate_eqn.(f{k}))
            gain_rate_eqn.(f{k}) = defaults.(f{k});
        end
    end
end

function src = local_cast_like_precision(src, sim)
    target = 'double';
    if isfield(sim, 'precision') && ~isempty(sim.precision)
        p = lower(char(string(sim.precision)));
        if strcmp(p, 'single')
            target = 'single';
        end
    end

    switch target
        case 'single'
            src = complex(single(src));
        otherwise
            src = complex(double(src));
    end
end

function tf = local_verbose(sim)
    tf = false;
    if isfield(sim, 'propagator_verbose') && ~isempty(sim.propagator_verbose)
        tf = tf || logical(sim.propagator_verbose);
    end
    if isfield(sim, 'debug') && ~isempty(sim.debug)
        tf = tf || logical(sim.debug);
    end
end

function y = tern(cond, a, b)
    if cond
        y = a;
    else
        y = b;
    end
end

function s = local_strjoin(C, sep)
    if exist('strjoin','builtin') || exist('strjoin','file')
        s = strjoin(C, sep);
    else
        if isempty(C)
            s = '';
            return;
        end
        s = C{1};
        for k = 2:numel(C)
            s = [s sep C{k}]; %#ok<AGROW>
        end
    end
end
