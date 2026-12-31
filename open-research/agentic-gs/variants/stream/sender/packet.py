# Modified or added by RSI-3D for Agentic GS Stream. See ../NOTICE.md for FreeTimeGS++ terms.
"""Quantization shared with the fixed LGS1 player."""


def pack_points(p, lo, step):
    import torch

    # Positions 3 x u16. Scales, unit quaternion, opacity logit and DC 11 x u8.
    xyz = ((p[:3] - lo) / step).round().clamp_(0, 65535).to(torch.int32)
    q = torch.nn.functional.normalize(p[9:13], dim=0)
    return (
        torch.cat(
            [
                xyz % 256,
                xyz // 256,
                (p[6:9] * 12 + 156).round().clamp_(0, 255),
                (q * 127 + 128).round().clamp_(1, 255),
                (p[13:14] * 8 + 128).round().clamp_(0, 255),
                (p[17:20] * 56 + 128).round().clamp_(0, 255),
            ]
        )
        .byte()
        .T.contiguous()
    )


def unpack_points(raw, lo, step):
    import torch

    data = raw.T.float()
    p = torch.zeros((20, raw.shape[0]), device=raw.device)
    p[:3] = lo + step * (data[:3] + 256 * data[3:6])
    p[6:9] = (data[6:9] - 156) / 12
    p[9:13] = (data[9:13] - 128) / 127
    p[13] = (data[13] - 128) / 8
    p[16] = 1
    p[17:20] = (data[14:] - 128) / 56
    return p
