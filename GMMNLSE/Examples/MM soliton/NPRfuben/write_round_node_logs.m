function [EnodeLog, CenterNodeLog, DelayNodeLog] = ...
    write_round_node_logs(rt, idx, EnodeLog, CenterNodeLog, DelayNodeLog, center_history, energy_history)
EnodeLog(rt,idx) = sum(energy_history(idx,:));
CenterNodeLog(rt,idx,:) = center_history(idx,:);
DelayNodeLog(rt,idx,:) = center_history(idx,:) - center_history(idx,1);
end
