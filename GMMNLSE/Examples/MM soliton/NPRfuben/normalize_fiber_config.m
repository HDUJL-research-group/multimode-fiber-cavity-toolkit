function fiber = normalize_fiber_config(fiber, gainModel, L0, makeLossless)
if isfield(fiber,'gain_modle') && ~isfield(fiber,'gain_model')
    fiber.gain_model = fiber.gain_modle;
end
fiber.gain_model = gainModel;
fiber.L0 = L0;
if makeLossless
    fiber.alpha = 0;
    fiber.lossless = true;
    if isfield(fiber,'gR'), fiber.gR = 0*fiber.gR; end
    if isfield(fiber,'gB'), fiber.gB = 0*fiber.gB; end
end
end
