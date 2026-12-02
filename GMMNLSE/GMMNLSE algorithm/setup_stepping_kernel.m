function [gpuDevice_Device,...
          cuda_SRSK,num_operations_SRSK,...
          cuda_sponRS,num_operations_sponRS,...
          cuda_MPA_psi_update,...
          cuda_mypagemtimes] = setup_stepping_kernel(sim,Nt,num_modes,...
                                                     rmc_yes)
%SETUP_STEPPING_KERNEL
% Set CUDA kernels for nonlinear SR/SK sums, spontaneous Raman, and MPA helpers.
%
% 关键修复：
%   必须让“步进函数家族”和“CUDA kernel 家族”保持一致。
%
% 现在 SteppingCaller_adaptive 已经把：
%   gain_model = 2 也映射到 *GaussianGain* 步进器
%   （尤其是多模时 -> stepping_MPA_MMGaussianGain_adaptive）
%
% 因此这里也必须把：
%   gain_model = 2 且多模
% 映射到：
%   GMMNLSE_nonlinear_sum_MMGaussianGain(_with_polarization)
%
% 否则会发生：
%   调用端按 MMGaussianGain ABI 传 15 个参数，
%   实际 kernel 却是普通核，只接受 13 个参数。

    %% Use the specified GPU
    if ~isfield(sim,'gpuDevice') || ~isstruct(sim.gpuDevice) || ...
            ~isfield(sim.gpuDevice,'Index')
        error('setup_stepping_kernel:GPUDeviceError', ...
              'Please set the GPU you are going to use by setting "sim.gpuDevice.Index".');
    end
    try
        % gpuDevice(index) resets the active device even when the index is
        % unchanged. Upstream has already constructed gpuArray inputs;
        % resetting here invalidates those arrays before the first FFT.
        gpuDevice_Device = gpuDevice();
    catch ME
        error('setup_stepping_kernel:GPUDeviceError', ...
              'Cannot access the active GPU device: %s',ME.message);
    end
    if gpuDevice_Device.Index ~= sim.gpuDevice.Index
        error('setup_stepping_kernel:GPUDeviceMismatch', ...
              ['Active GPU is %d but sim.gpuDevice.Index is %d. ' ...
               'Select the requested device before constructing gpuArray inputs.'], ...
              gpuDevice_Device.Index,sim.gpuDevice.Index);
    end

    %% SR, SK kernel family selection
    % -------- unified semantic rule --------
    % If SteppingCaller_adaptive will use a GaussianGain-family stepping kernel,
    % then the CUDA SRSK kernel must also be the GaussianGain-family kernel.
    %
    % For this project’s current logic:
    %   gain_model == 0  -> nogain family
    %   gain_model == 1  -> GaussianGain family
    %   gain_model == 2  -> rate-gain compatibility path, but internally also
    %                       uses GaussianGain-family stepping kernels
    %
    % MMGaussianGain kernel is needed only for multimode cases.
    isOriginalRateGainStepper = isfield(sim,'original_rate_gain_stepper') && ...
        logical(sim.original_rate_gain_stepper);
    isGaussianFamily = ismember(double(sim.gain_model), [1 2]) && ...
        ~isOriginalRateGainStepper;
    isMultimode      = (numel(sim.midx) ~= 1);

    if isGaussianFamily && isMultimode
        gain_str = '_MMGaussianGain';
    else
        gain_str = '';
    end

    %% Polarization modes
    if sim.scalar
        polar_str = '';
    else
        polar_str = '_with_polarization';
    end

    %% Nonlinear term kernel filename
    SRSK_filename = ['GMMNLSE_nonlinear_sum' gain_str polar_str];

    switch SRSK_filename
        case 'GMMNLSE_nonlinear_sum'
            num_operations_SRSK = 2;

        case {'GMMNLSE_nonlinear_sum_with_polarization', ...
              'GMMNLSE_nonlinear_sum_MMGaussianGain'}
            num_operations_SRSK = 3;

        case 'GMMNLSE_nonlinear_sum_MMGaussianGain_with_polarization'
            num_operations_SRSK = 4;

        otherwise
            error('setup_stepping_kernel:UnknownKernelFamily', ...
                  'Unsupported kernel family: %s', SRSK_filename);
    end

    %% Number of parallel slices
    if isequal(sim.step_method,'MPA')
        M = sim.MPA.M + 1;
    else
        M = 1;
    end

    %% Main nonlinear CUDA kernel
    cuda_SRSK = setup_kernel_SRSK(SRSK_filename, sim.cuda_dir_path, Nt, M, ...
                                  num_operations_SRSK, num_modes^2);

    %% MPA psi update kernel
    if isequal(sim.step_method,'MPA')
        cuda_MPA_psi_update = setup_kernel_MPA_coeff('MPA_psi_update', ...
                                                     sim.cuda_dir_path, Nt, M, num_modes);
    else
        cuda_MPA_psi_update = [];
    end

    %% Random mode coupling kernel
    if ~exist('rmc_yes','var')
        rmc_yes = false;
    end

    if rmc_yes
        cuda_mypagemtimes = setup_kernel_mypagemtimes('mypagemtimes', ...
                                                      sim.cuda_dir_path, Nt, M, num_modes);
    else
        cuda_mypagemtimes = [];
    end

    %% Spontaneous Raman kernel
    sponRS_filename = ['GMMNLSE_sponRS_sum' polar_str];

    switch sponRS_filename
        case 'GMMNLSE_sponRS_sum'
            num_operations_sponRS = 1;

        case 'GMMNLSE_sponRS_sum_with_polarization'
            num_operations_sponRS = 2;

        otherwise
            error('setup_stepping_kernel:UnknownSponRSKernel', ...
                  'Unsupported spontaneous Raman kernel family: %s', sponRS_filename);
    end

    cuda_sponRS = setup_kernel_SRSK(sponRS_filename, sim.cuda_dir_path, Nt, M, ...
                                    num_operations_sponRS, num_modes^2);
end
