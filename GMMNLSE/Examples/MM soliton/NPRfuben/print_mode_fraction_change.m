function print_mode_fraction_change(E_before_modes, E_after_modes)
pctB = 100 * E_before_modes / max(sum(E_before_modes), eps);
pctA = 100 * E_after_modes  / max(sum(E_after_modes),  eps);
fprintf('[Filter] mode fractions (before -> after):\n');
for m = 1:numel(pctB)
    fprintf('  m%-2d: %6.2f%% -> %6.2f%%\n', m, pctB(m), pctA(m));
end
end
