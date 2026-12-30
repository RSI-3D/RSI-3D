import argparse
import ast
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace


def saved_config(path):
    node = ast.parse(path.read_text(), mode="eval").body
    if (
        not isinstance(node, ast.Call)
        or node.args
        or getattr(node.func, "id", None) != "Namespace"
    ):
        raise ValueError(f"Invalid saved arguments in {path}")
    return {key.arg: ast.literal_eval(key.value) for key in node.keywords}


def load(args):
    own_repo = Path(__file__).resolve().parents[1]
    sys.path[:] = [str(args.repo.resolve())] + [
        p for p in sys.path if Path(p).resolve() != own_repo
    ]
    from arguments import ModelParams, PipelineParams
    from scene import GaussianModel, dataset_readers
    from utils.camera_utils import cameraList_from_camInfos

    parser = argparse.ArgumentParser()
    model_args = ModelParams(parser)
    pipe_args = PipelineParams(parser)
    defaults = vars(parser.parse_args([]))
    defaults.update(saved_config(args.checkpoint / "cfg_args"))
    source_path = getattr(args, "source_path", None)
    if source_path is not None:
        defaults["source_path"] = str(source_path.resolve())
    defaults.update(
        model_path=str(args.checkpoint.resolve()),
        eval=True,
        data_device="cuda" if args.method == "4d_scaffold" else "cpu",
    )
    dataset = model_args.extract(SimpleNamespace(**defaults))
    pipe = pipe_args.extract(SimpleNamespace(**defaults))

    model = GaussianModel(
        **{
            k: getattr(dataset, k)
            for k in inspect.signature(GaussianModel).parameters
            if hasattr(dataset, k)
        }
    )
    info = dataset_readers.sceneLoadTypeCallbacks["Colmap"](
        dataset.source_path, dataset.images, True, dataset.lod
    )
    model.set_appearance(len(info.train_cameras))
    folder = Path(dataset.model_path) / "point_cloud" / f"iteration_{args.iteration}"
    model.load_ply_sparse_gaussian(str(folder / "point_cloud.ply"))
    model.load_mlp_checkpoints(str(folder))
    model.eval()
    cams = cameraList_from_camInfos(info.test_cameras, 1.0, dataset)
    return model, pipe, cams, [], args.iteration, bool(dataset.white_background)
