import atexit
import json
import sys

STATE = {}


def capture_loop(loop, res) -> None:
    try:
        a = loop.args
        flags = ["--iters", "--sh-degree", "--backward-pixel-stride", "--lr-recipe",
                 "--densify-to", "--lambda-ssim", "--sad-lambda-l2", "--max-splats",
                 "--downsample", "--width", "--height", "--sample-mode", "--reset-every"]
        STATE.clear()
        STATE.update({
            "explicit": [f for f in flags if f in sys.argv],
            "argv0": sys.argv[:1],
            "iters": int(a.iters),
            "sh": int(a.sh_degree),
            "stride": int(a.backward_pixel_stride),
            "densify": [int(a.densify_from), int(a.densify_to), int(a.densify_every)],
            "reset": int(a.reset_every),
            "l2": float(getattr(a, "sad_lambda_l2", -1)),
            "ssim": float(a.lambda_ssim),
            "max_splats": int(a.max_splats),
            "count": int(loop.runtime.pipeline.primitives.count()),
            "active_sh": int(loop.runtime.pipeline.active_sh_degree),
            "wh": [int(loop.scene.width), int(loop.scene.height)],
            "extent": round(float(loop.scene.extent), 3),
            "lens": round(float(getattr(a, "lens_strength", 0.0) or 0.0), 4),
            "loop_s": round(float(res.wall_time_seconds), 3),
            "torch_loaded": "torch" in sys.modules,
            "fast_rb_ok": not bool(getattr(loop.runtime.pipeline.primitives, "_fast_rb_failed", True)),
        })
    except Exception as e:
        STATE["err"] = str(e)


def _dump() -> None:
    try:
        if STATE:
            print("DIAG_JSON " + json.dumps(STATE, separators=(",", ":")), flush=True)
    except Exception:
        pass


atexit.register(_dump)
