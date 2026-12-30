"""Training and rendering share a radial camera response in image-width units."""

linear = 0.81
quartic = 0.28
pedestal = 0.06
learn_lens = True
filter_var = 0.28
alpha_filter = 0.964
alpha_bias = -0.031
curve = 0.7


def lens_strength(model):
    return model._rotation.norm(dim=1).mean().item() - 1.0
