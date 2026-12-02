function tf = resolve_gpu_flag(wantGPU)
tf = false;
if ~wantGPU
    return;
end
try
    tf = (gpuDeviceCount > 0);
catch
    tf = false;
end
end
