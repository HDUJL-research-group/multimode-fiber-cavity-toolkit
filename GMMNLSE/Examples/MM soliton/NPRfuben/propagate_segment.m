function [field, out_meta] = propagate_segment(field, fiber, simSeg, gainStruct)
%PROPAGATE_SEGMENT
% 关键修复：
%   1) 不再把旧 gpuArray 句柄当状态直接往下传
%   2) 每段传播前，从 fields_cpu 重建 fresh backend 副本
%   3) 每段传播后，立刻回写 fields_cpu

    out_meta = struct();
    verbose = local_verbose(simSeg);

    if verbose
        fprintf('[SEG] enter propagate_segment | gain_model=%d | gpu=%d | step=%s | L0=%.4g m | deltaZ=%.3e | min=%.3e | max=%.3e\n', ...
            simSeg.gain_model, logical(simSeg.gpu_yes), simSeg.step_method, fiber.L0, ...
            simSeg.deltaZ, simSeg.adaptive_deltaZ.min_deltaZ, simSeg.adaptive_deltaZ.max_deltaZ);
        drawnow;
    end

    % -------- authoritative CPU mirror --------
    if ~isfield(field, 'fields_cpu') || isempty(field.fields_cpu)
        field.fields_cpu = local_to_cpu(field.fields);
        field.fields_cpu = local_cast_complex(field.fields_cpu, local_target_class(simSeg));
    end

    field.dt = double(field.dt);

    % -------- build fresh initial condition --------
    ic = struct();
    ic.dt = field.dt;
    ic.f0 = simSeg.f0;
    if isfield(simSeg, 'input_in_frequency_domain') && logical(simSeg.input_in_frequency_domain)
        ic_src = fft(field.fields_cpu, [], 1);
    else
        ic_src = field.fields_cpu;
    end
    ic.fields_cpu = local_cast_complex(ic_src, local_target_class(simSeg));

    if isfield(simSeg, 'gpu_yes') && simSeg.gpu_yes
        ic.fields = gpuArray(ic.fields_cpu);
    else
        ic.fields = ic.fields_cpu;
    end
    if nargin >= 4 && isstruct(gainStruct) && isfield(gainStruct, 'include_ASE') && ...
            logical(gainStruct.include_ASE)
        Nt = size(ic.fields_cpu, 1);
        M = size(ic.fields_cpu, 2);
        if isfield(field, 'Power') && isstruct(field.Power) && ...
                isfield(field.Power, 'ASE') && isstruct(field.Power.ASE)
            ic.Power = field.Power;
        else
            ase0 = zeros(Nt, M, 'like', ic.fields_cpu);
            ic.Power = struct('ASE', struct('forward', ase0, 'backward', ase0));
        end
    end

    if verbose
        fprintf('[SEG] before GMMNLSE_propagate\n');
        drawnow;
    end

    tProp = tic;
    out = GMMNLSE_propagate(fiber, ic, simSeg, gainStruct);
    propTime = toc(tProp);
    out_meta.seconds = propTime;
    if isfield(simSeg, 'capture_history') && logical(simSeg.capture_history)
        if isfield(out, 'fields') && ~isempty(out.fields)
            out_meta.history_fields = local_to_cpu(out.fields);
        end
        if isfield(out, 'z') && ~isempty(out.z)
            out_meta.history_z = double(local_to_cpu(out.z));
        end
        if isfield(out, 'dt') && ~isempty(out.dt)
            out_meta.history_dt = double(local_to_cpu(out.dt));
        end
    end
    if isfield(out, 'saved_data')
        out_meta.saved_data = out.saved_data;
    end
    if isfield(out, 'Power')
        out_meta.Power = out.Power;
    end
    if isfield(out, 'N2')
        out_meta.N2 = out.N2;
    end

    if verbose
        fprintf('[SEG] after GMMNLSE_propagate | dt=%.2fs\n', propTime);
        drawnow;
    end

    % -------- last snapshot -> CPU mirror --------
    Ulast = take_last_snapshot(out.fields);
    Ulast = local_to_cpu(Ulast);
    field.fields_cpu = local_cast_complex(Ulast, local_target_class(simSeg));

    % -------- rebuild working copy --------
    if isfield(simSeg, 'gpu_yes') && simSeg.gpu_yes
        field.fields = gpuArray(field.fields_cpu);
    else
        field.fields = field.fields_cpu;
    end

    if isfield(out, 'dt') && ~isempty(out.dt)
        field.dt = double(local_to_cpu(out.dt));
    end

    if verbose
        fprintf('[SEG] exit propagate_segment\n');
        drawnow;
    end
end

function x = local_to_cpu(x)
    if isa(x, 'gpuArray')
        x = gather(x);
    end
end

function cls = local_target_class(simSeg)
    cls = 'double';
    if isfield(simSeg, 'precision') && ~isempty(simSeg.precision)
        prec = lower(char(string(simSeg.precision)));
        if strcmp(prec, 'single')
            cls = 'single';
        end
    end
end

function x = local_cast_complex(x, cls)
    if isa(x, 'gpuArray')
        x = gather(x);
    end
    switch cls
        case 'single'
            x = complex(single(x));
        otherwise
            x = complex(double(x));
    end
end

function tf = local_verbose(simSeg)
    tf = false;
    if isfield(simSeg, 'propagator_verbose') && ~isempty(simSeg.propagator_verbose)
        tf = tf || logical(simSeg.propagator_verbose);
    end
    if isfield(simSeg, 'debug') && ~isempty(simSeg.debug)
        tf = tf || logical(simSeg.debug);
    end
end
