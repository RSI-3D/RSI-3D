"""Training and rendering share a radial camera response in image-width units."""
linear = .81
quartic = .28
pedestal = .06
learn_lens = True
filter_var = .28
alpha_filter = 0.964
alpha_bias = -.031
curve = .7


def lens_strength(model):
    return model._rotation.norm(dim=1).mean().item() - 1.
