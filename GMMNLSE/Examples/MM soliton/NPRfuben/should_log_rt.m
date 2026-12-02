function tf = should_log_rt(rt, project)
%SHOULD_LOG_RT Decide whether current round trip should print logs.

    if isfield(project, 'verbose') && ~project.verbose
        tf = false;
        return;
    end

    stride = 5;
    if isfield(project, 'runtime') && isfield(project.runtime, 'log_stride')
        stride = project.runtime.log_stride;
    end

    maxRT = inf;
    if isfield(project, 'maxRT')
        maxRT = project.maxRT;
    end

    tf = (rt == 1) || (rt == maxRT) || (mod(rt, stride) == 0);
end
