# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Training schedule shared by all inputs."""

STEPS = 29200
SH_INTERVAL = 20
DEGREE = 3
BAND_STEPS = 1000
INITIAL_GATE = -0.955
LOG_SCALE_OFFSET = 0.0
MEAN_RATE = 1.0
VELOCITY_RATE = 1.2
SPATIAL_DECAY = 0.01
SH_RATE = 1.0
COLOR_START = 2800
COLOR_RATE = 1.0
LR_FLOOR = 0.38
LR_SLOPE = 3.0
RELOCATION_STOP = 0.82
GRAD_WEIGHT = 1.0
TAIL = 1500
STRIDE_FRACTION = 0.585
SSIM_WEIGHT = 0.255
# Real and synthesized loss weights, magnitude, phase, target lift,
# diagonal filter, broad filter and normalizing luminance.
ORIENT = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02)
ROBUST_EPS = 0.0
SQUARED_WEIGHT = 2.25
OPACITY_PENALTY = 0.01
SCALE_PENALTY = 0.01
GATE_REWARD = 0.001
COLOR_PENALTY = 0.00025
PERCEPTUAL_START = 400
PERCEPTUAL_INTERVAL = 3
PERCEPTUAL_WEIGHT = 0.0465
SHAPE_RATE = 1.0
ALPHA_RATE = 1.0
DC_RATE = 1.0
GATE_RATE = 1.0
TIME_RATE = 1.0
DENSE_SSIM = 0.28
# Sparse and full-resolution structure terms after initial geometry.
SETTLED = (0.284, 0.368)
# Energy fraction, gentle texture gain, noise power and rolloff.
MOMENTS = (0.0, 0.0, 0.000218, 0.0)
