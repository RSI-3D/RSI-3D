import os
import re
import shutil
import tempfile
from pathlib import Path

import gsplat
from torch.utils.cpp_extension import load


EXT_MIN_CPP = """
#include <torch/extension.h>
#include "Ops.h"
#include "Cameras.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::enum_<gsplat::CameraModelType>(m, "CameraModelType")
        .value("PINHOLE", gsplat::CameraModelType::PINHOLE)
        .value("ORTHO", gsplat::CameraModelType::ORTHO)
        .value("FISHEYE", gsplat::CameraModelType::FISHEYE)
        .value("FTHETA", gsplat::CameraModelType::FTHETA)
        .export_values();

    m.def("spherical_harmonics_fwd", &gsplat::spherical_harmonics_fwd);
    m.def("spherical_harmonics_bwd", &gsplat::spherical_harmonics_bwd);
    m.def("adam", &gsplat::adam);
    m.def("intersect_tile", &gsplat::intersect_tile);
    m.def("intersect_offset", &gsplat::intersect_offset);
    m.def("projection_ewa_3dgs_fused_fwd", &gsplat::projection_ewa_3dgs_fused_fwd);
    m.def("projection_ewa_3dgs_fused_bwd", &gsplat::projection_ewa_3dgs_fused_bwd);
    m.def("projection_ewa_3dgs_packed_fwd", &gsplat::projection_ewa_3dgs_packed_fwd);
    m.def("projection_ewa_3dgs_packed_bwd", &gsplat::projection_ewa_3dgs_packed_bwd);
    m.def("rasterize_to_pixels_3dgs_fwd", &gsplat::rasterize_to_pixels_3dgs_fwd);
    m.def("rasterize_to_pixels_3dgs_bwd", &gsplat::rasterize_to_pixels_3dgs_bwd);

    py::enum_<ShutterType>(m, "ShutterType")
        .value("ROLLING_TOP_TO_BOTTOM", ShutterType::ROLLING_TOP_TO_BOTTOM)
        .value("ROLLING_LEFT_TO_RIGHT", ShutterType::ROLLING_LEFT_TO_RIGHT)
        .value("ROLLING_BOTTOM_TO_TOP", ShutterType::ROLLING_BOTTOM_TO_TOP)
        .value("ROLLING_RIGHT_TO_LEFT", ShutterType::ROLLING_RIGHT_TO_LEFT)
        .value("GLOBAL", ShutterType::GLOBAL)
        .export_values();

    py::class_<UnscentedTransformParameters>(m, "UnscentedTransformParameters")
        .def(py::init<>())
        .def_readwrite("alpha", &UnscentedTransformParameters::alpha)
        .def_readwrite("beta", &UnscentedTransformParameters::beta)
        .def_readwrite("kappa", &UnscentedTransformParameters::kappa)
        .def_readwrite("in_image_margin_factor", &UnscentedTransformParameters::in_image_margin_factor)
        .def_readwrite("require_all_sigma_points_valid", &UnscentedTransformParameters::require_all_sigma_points_valid);

    py::enum_<FThetaCameraDistortionParameters::PolynomialType>(m, "FThetaPolynomialType")
        .value("PIXELDIST_TO_ANGLE", FThetaCameraDistortionParameters::PolynomialType::PIXELDIST_TO_ANGLE)
        .value("ANGLE_TO_PIXELDIST", FThetaCameraDistortionParameters::PolynomialType::ANGLE_TO_PIXELDIST)
        .export_values();

    py::class_<FThetaCameraDistortionParameters>(m, "FThetaCameraDistortionParameters")
        .def(py::init<>())
        .def_readwrite("reference_poly", &FThetaCameraDistortionParameters::reference_poly)
        .def_readwrite("pixeldist_to_angle_poly", &FThetaCameraDistortionParameters::pixeldist_to_angle_poly)
        .def_readwrite("angle_to_pixeldist_poly", &FThetaCameraDistortionParameters::angle_to_pixeldist_poly)
        .def_readwrite("max_angle", &FThetaCameraDistortionParameters::max_angle)
        .def_readwrite("linear_cde", &FThetaCameraDistortionParameters::linear_cde);
}
"""


def main():
    repo_root = Path(__file__).resolve().parent
    out_so = repo_root / '_prebuilt_gsplat_cuda.so'

    g_cuda = Path(gsplat.__file__).resolve().parent / 'cuda'
    csrc = g_cuda / 'csrc'

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src_dir = work / 'src'
        bld_dir = work / 'bld'
        src_dir.mkdir(parents=True)
        bld_dir.mkdir(parents=True)

        # Instantiate only 3-channel RGB rasterization kernels instead of all 19 channel templates
        for fn in ('RasterizeToPixels3DGSFwd.cu', 'RasterizeToPixels3DGSBwd.cu'):
            txt = (csrc / fn).read_text()
            txt = re.sub(
                r'^__INS__\(\d+\)\s*$',
                lambda m: m.group(0) if '(3)' in m.group(0) else '',
                txt,
                flags=re.M,
            )
            (src_dir / fn).write_text(txt)

        rast_txt = (csrc / 'Rasterization.cpp').read_text()
        rast_txt = rast_txt.split('rasterize_to_indices_3dgs')[0]
        rast_txt = rast_txt.rsplit('std::tuple', 1)[0] + '\n} // namespace gsplat\n'
        rast_txt = re.sub(
            r'^\s*__LAUNCH_KERNEL__\(\d+\)\s*$',
            lambda m: m.group(0) if '(3)' in m.group(0) else '',
            rast_txt,
            flags=re.M,
        )
        (src_dir / 'Rasterization_min.cpp').write_text(rast_txt)

        proj_txt = (csrc / 'Projection.cpp').read_text()
        p_start = proj_txt.index(
            'std::tuple<\n    at::Tensor,\n    at::Tensor,\n    at::Tensor,\n    at::Tensor,\n    at::Tensor>\nprojection_ewa_3dgs_fused_fwd'
        )
        p_before_2d = proj_txt[:proj_txt.index('projection_2dgs_fused_fwd')].rsplit('std::tuple', 1)[0]
        ns_hdr = proj_txt[:proj_txt.index('namespace gsplat {') + len('namespace gsplat {')]
        proj_min = ns_hdr + '\n' + p_before_2d[p_start:] + '\n} // namespace gsplat\n'
        (src_dir / 'Projection_min.cpp').write_text(proj_min)

        (src_dir / 'ext_min.cpp').write_text(EXT_MIN_CPP)

        sources = [
            str(src_dir / 'ext_min.cpp'),
            str(src_dir / 'Projection_min.cpp'),
            str(src_dir / 'Rasterization_min.cpp'),
            str(src_dir / 'RasterizeToPixels3DGSFwd.cu'),
            str(src_dir / 'RasterizeToPixels3DGSBwd.cu'),
            str(csrc / 'ProjectionEWA3DGSFused.cu'),
            str(csrc / 'ProjectionEWA3DGSPacked.cu'),
            str(csrc / 'Adam.cpp'),
            str(csrc / 'AdamCUDA.cu'),
            str(csrc / 'Intersect.cpp'),
            str(csrc / 'IntersectTile.cu'),
            str(csrc / 'SphericalHarmonics.cpp'),
            str(csrc / 'SphericalHarmonicsCUDA.cu'),
        ]
        inc = [str(g_cuda / 'include'), str(csrc), str(csrc / 'third_party' / 'glm')]
        os.environ['MAX_JOBS'] = '4'
        load(
            name='gsplat_cuda',
            sources=sources,
            extra_cflags=['-O3', '-Wno-attributes'],
            extra_cuda_cflags=['-O3', '-use_fast_math'],
            extra_include_paths=inc,
            build_directory=str(bld_dir),
            verbose=False,
        )
        built_so = next(bld_dir.glob('gsplat_cuda*.so'))
        shutil.copy2(built_so, out_so)


if __name__ == '__main__':
    main()
