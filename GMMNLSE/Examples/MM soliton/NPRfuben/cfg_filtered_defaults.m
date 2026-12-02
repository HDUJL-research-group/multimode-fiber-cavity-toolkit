function cfg = cfg_filtered_defaults()
%CFG_FILTERED_DEFAULTS Convergence thresholds + propagation defaults.
%
% 关键修复：
%   1) tolFix 现在对应“时间+相位对齐后的残差”，不再沿用不现实的 1e-3
%   2) 默认不强制 WalkRMS 参与收敛停止，避免诊断 wrap-around 导致永不收敛

cfg.maxRT = 20;
cfg.win   = 8;

cfg.tolEnergy     = 5e-3;
cfg.tolFrac       = 1e-2;
cfg.tolFix        = 0.15;
cfg.tolSpec       = 5e-3;
cfg.tolWalk_fs    = 5e3;
cfg.tolWalk_delta = 0.5;

cfg.requireWalk = false;
cfg.requireSpec = true;
cfg.requireFix  = true;

cfg.ref_mode_policy = 'packet';
cfg.center_energy_threshold_J = 1e-18;

cfg.simA.deltaZ              = 2e-3;
cfg.simA.adaptive_min_deltaZ = 1e-4;
cfg.simA.adaptive_max_deltaZ = 5e-2;

cfg.simB.deltaZ              = 5e-3;
cfg.simB.adaptive_min_deltaZ = 2e-4;
cfg.simB.adaptive_max_deltaZ = 1e-1;

cfg.simS.deltaZ              = 5e-3;
cfg.simS.adaptive_min_deltaZ = 1e-4;
cfg.simS.adaptive_max_deltaZ = 5e-2;

cfg.verbose = true;
end
