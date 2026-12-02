function results = package_results(U_port_final, U_cavity_final, dt_ps, t_ps, f0_THz, save_z, center_history, energy_history, ...
    Elog, CenterLog, EportLog, FracLog, FixRes, Dspec, WalkRMS, ...
    EnodeLog, CenterNodeLog, DelayNodeLog, rt_final, varargin)
%PACKAGE_RESULTS Standardize final solver outputs for plotting and post-analysis.
%
% 可选输入：
%   varargin{1} = output_snapshots
%   varargin{2} = output_snapshot_rt
%   varargin{3} = FixRes_raw
%   varargin{4} = FixRes_phase
%   varargin{5} = FixShift
%   varargin{6} = node_field_history
%   varargin{7} = segment_history

    U_oc = double(gather_if_needed(take_last_snapshot(U_port_final)));
    U_cav = double(gather_if_needed(take_last_snapshot(U_cavity_final)));

    results = struct();
    results.t_ps = t_ps;
    results.dt_ps = dt_ps;
    results.Nt = size(U_cav,1);
    results.lambda0_nm = 299792.458 / f0_THz;
    results.f0_THz = f0_THz;

    results.U_OC_final = U_oc;
    results.U_cavity_final = U_cav;

    results.energy_history_pJ = energy_history;
    results.center_history_ps = center_history;
    results.save_z_m = save_z;

    results.Elog_pJ = Elog(1:rt_final);
    results.CenterLog_ps = CenterLog(1:rt_final,:);
    results.EportLog_pJ = EportLog(1:rt_final);
    results.FracLog = FracLog(1:rt_final,:);
    results.FixRes = FixRes(1:rt_final);
    results.Dspec = Dspec(1:rt_final);
    results.WalkRMS_fs = WalkRMS(1:rt_final);

    results.EnodeLog_pJ = EnodeLog(1:rt_final,:);
    results.CenterNodeLog_ps = CenterNodeLog(1:rt_final,:,:);
    results.DelayNodeLog_ps = DelayNodeLog(1:rt_final,:,:);

    results.U_port_snapshots = {};
    results.U_port_snapshot_rt = [];
    results.FixRes_raw = [];
    results.FixRes_phase = [];
    results.FixShift = [];
    results.node_field_history = {};
    results.segment_history = struct();

    if numel(varargin) >= 1
        output_snapshots = varargin{1};
        if ~isempty(output_snapshots)
            nKeep = min(rt_final, numel(output_snapshots));
            results.U_port_snapshots = output_snapshots(1:nKeep);
        end
    end

    if numel(varargin) >= 2
        output_snapshot_rt = varargin{2};
        if ~isempty(output_snapshot_rt)
            nKeep = min(rt_final, numel(output_snapshot_rt));
            results.U_port_snapshot_rt = output_snapshot_rt(1:nKeep);
        end
    end

    if numel(varargin) >= 3 && ~isempty(varargin{3})
        results.FixRes_raw = varargin{3}(1:rt_final);
    end
    if numel(varargin) >= 4 && ~isempty(varargin{4})
        results.FixRes_phase = varargin{4}(1:rt_final);
    end
    if numel(varargin) >= 5 && ~isempty(varargin{5})
        results.FixShift = varargin{5}(1:rt_final);
    end
    if numel(varargin) >= 6 && ~isempty(varargin{6})
        results.node_field_history = varargin{6};
    end
    if numel(varargin) >= 7 && ~isempty(varargin{7})
        results.segment_history = varargin{7};
    end

    results.rounds_completed = rt_final;
    results.field_snapshot_source = 'output_port';
end
