function print_fiber_info(tag, info)
fprintf('[%s]\n  folder: %s\n  betas:  %s\n  S_tensors: %s\n  M_avail=%d, M_used=%d\n', ...
    tag, info.folder, info.betasFile, info.Sfile, info.M_avail, info.M_used);
end
