#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>
#include <exception>
#include "api.h"

namespace {

static PyObject* py_train_step_raw(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 34) {
        PyErr_SetString(PyExc_TypeError, "train_step_raw expects 34 arguments");
        return nullptr;
    }

    const int W = (int)PyLong_AsLong(args[0]);
    const int H = (int)PyLong_AsLong(args[1]);
    const float tan_fovx = (float)PyFloat_AsDouble(args[2]);
    const float tan_fovy = (float)PyFloat_AsDouble(args[3]);
    const float scale_modifier = (float)PyFloat_AsDouble(args[4]);
    const float mult = (float)PyFloat_AsDouble(args[5]);
    const float lambda_dssim = (float)PyFloat_AsDouble(args[6]);
    const float grad_scale = (float)PyFloat_AsDouble(args[7]);
    const int active_sh_deg = (int)PyLong_AsLong(args[8]);
    const int max_sh_rest_coeffs = (int)PyLong_AsLong(args[9]);
    const int P = (int)PyLong_AsLong(args[10]);

    const float* bg = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[11]));
    const float* view = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[12]));
    const float* proj = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[13]));
    const float* cam_pos = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[14]));
    const float* gt = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[15]));

    const float* xyz = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[16]));
    const float* dc = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[17]));
    const float* sh = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[18]));
    const float* opac = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[19]));
    const float* scale = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[20]));
    const float* rot = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[21]));

    float* g_xyz = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[22]));
    float* g_dc = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[23]));
    float* g_sh = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[24]));
    float* g_opac = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[25]));
    float* g_scale = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[26]));
    float* g_rot = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[27]));

    const bool accum_stats = PyObject_IsTrue(args[28]) != 0;
    float* max_radii2D = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[29]));
    float* xyz_grad_accum = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[30]));
    float* xyz_grad_accum_abs = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[31]));
    float* denom = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[32]));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(PyLong_AsUnsignedLongLong(args[33]));

    if (PyErr_Occurred()) return nullptr;

    try {
        auto& ws = fastgs::get_workspace();
        auto fwd = fastgs::raster_forward_train(
            ws, P, active_sh_deg, max_sh_rest_coeffs,
            W, H, tan_fovx, tan_fovy, scale_modifier, mult,
            bg, view, proj, cam_pos,
            xyz, dc, sh, opac, scale, rot,
            stream);

        const size_t plane3 = 3 * size_t(W) * size_t(H);
        float* dm_dmu1 = ws.img_work_buf + plane3;
        float* dm_dsigma1_sq = ws.img_work_buf + 2 * plane3;
        float* dm_dsigma12 = ws.img_work_buf + 3 * plane3;
        float* dL_dimg = ws.img_work_buf + 4 * plane3;
        fastgs::fused_l1_ssim_fwd_bwd(
            H, W, lambda_dssim, grad_scale,
            fwd.out_color, gt,
            dm_dmu1, dm_dsigma1_sq, dm_dsigma12,
            dL_dimg, stream);

        fastgs::raster_backward_accum(
            ws, P, active_sh_deg, max_sh_rest_coeffs,
            fwd.num_rendered, fwd.num_buckets_cap,
            W, H, tan_fovx, tan_fovy, scale_modifier,
            bg, view, proj, cam_pos,
            xyz, dc, sh, opac, scale, rot,
            dL_dimg,
            g_xyz, g_dc, g_sh, g_opac, g_scale, g_rot,
            accum_stats,
            max_radii2D, xyz_grad_accum, xyz_grad_accum_abs, denom,
            stream);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }

    Py_RETURN_NONE;
}

static PyObject* py_adam_step_raw(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 11) {
        PyErr_SetString(PyExc_TypeError, "adam_step_raw expects 11 arguments");
        return nullptr;
    }

    PyObject* seqs[7] = {nullptr};
    for (int s = 0; s < 7; ++s) {
        seqs[s] = PySequence_Fast(args[s], "expected sequence");
        if (!seqs[s]) {
            for (int k = 0; k < s; ++k) Py_DECREF(seqs[k]);
            return nullptr;
        }
    }

    const int n = (int)PySequence_Fast_GET_SIZE(seqs[0]);
    const double beta1 = PyFloat_AsDouble(args[7]);
    const double beta2 = PyFloat_AsDouble(args[8]);
    const double eps = PyFloat_AsDouble(args[9]);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(PyLong_AsUnsignedLongLong(args[10]));

    if (PyErr_Occurred()) {
        for (int s = 0; s < 7; ++s) Py_DECREF(seqs[s]);
        return nullptr;
    }

    PyObject** p_items = PySequence_Fast_ITEMS(seqs[0]);
    PyObject** g_items = PySequence_Fast_ITEMS(seqs[1]);
    PyObject** ea_items = PySequence_Fast_ITEMS(seqs[2]);
    PyObject** eas_items = PySequence_Fast_ITEMS(seqs[3]);
    PyObject** numel_items = PySequence_Fast_ITEMS(seqs[4]);
    PyObject** lr_items = PySequence_Fast_ITEMS(seqs[5]);
    PyObject** step_items = PySequence_Fast_ITEMS(seqs[6]);

    for (int base = 0; base < n; base += 6) {
        int chunk = std::min(6, n - base);
        fastgs::MultiAdamArgs margs{};
        margs.n_tensors = chunk;
        margs.beta1 = (float)beta1;
        margs.beta2 = (float)beta2;
        margs.eps = (float)eps;
        margs.offset[0] = 0;
        for (int i = 0; i < chunk; ++i) {
            int idx = base + i;
            margs.param[i] = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(p_items[idx]));
            margs.grad[i] = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(g_items[idx]));
            margs.exp_avg[i] = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(ea_items[idx]));
            margs.exp_avg_sq[i] = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(eas_items[idx]));

            int numel = (int)PyLong_AsLong(numel_items[idx]);
            double lr = PyFloat_AsDouble(lr_items[idx]);
            double step = PyFloat_AsDouble(step_items[idx]);
            double bc1 = 1.0 - std::pow(beta1, step);
            double bc2 = 1.0 - std::pow(beta2, step);
            margs.step_size[i] = (float)(lr / bc1);
            margs.bc2_sqrt[i] = (float)std::sqrt(bc2);
            margs.len[i] = numel;
            margs.offset[i + 1] = margs.offset[i] + ((numel + 3) & ~3);
        }
        fastgs::launch_multi_tensor_adam(margs, stream);
    }

    for (int s = 0; s < 7; ++s) Py_DECREF(seqs[s]);
    if (PyErr_Occurred()) return nullptr;
    Py_RETURN_NONE;
}

static PyObject* py_render_infer_raw(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 21) {
        PyErr_SetString(PyExc_TypeError, "render_infer_raw expects 21 arguments");
        return nullptr;
    }

    const int W = (int)PyLong_AsLong(args[0]);
    const int H = (int)PyLong_AsLong(args[1]);
    const float tan_fovx = (float)PyFloat_AsDouble(args[2]);
    const float tan_fovy = (float)PyFloat_AsDouble(args[3]);
    const float scale_modifier = (float)PyFloat_AsDouble(args[4]);
    const float mult = (float)PyFloat_AsDouble(args[5]);
    const int active_sh_deg = (int)PyLong_AsLong(args[6]);
    const int max_sh_rest_coeffs = (int)PyLong_AsLong(args[7]);
    const int P = (int)PyLong_AsLong(args[8]);

    const float* bg = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[9]));
    const float* view = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[10]));
    const float* proj = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[11]));
    const float* cam_pos = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[12]));

    const float* xyz = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[13]));
    const float* dc = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[14]));
    const float* sh = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[15]));
    const float* opac = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[16]));
    const float* scale = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[17]));
    const float* rot = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[18]));
    float* out_color = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[19]));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(PyLong_AsUnsignedLongLong(args[20]));

    if (PyErr_Occurred()) return nullptr;

    try {
        auto& ws = fastgs::get_workspace();
        fastgs::raster_forward_infer(
            ws, P, active_sh_deg, max_sh_rest_coeffs,
            W, H, tan_fovx, tan_fovy, scale_modifier, mult,
            bg, view, proj, cam_pos,
            xyz, dc, sh, opac, scale, rot,
            out_color, stream);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }

    Py_RETURN_NONE;
}

static PyObject* py_count_metric_cached_raw(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "count_metric_cached_raw expects 3 arguments");
        return nullptr;
    }
    const int* metric_map = reinterpret_cast<const int*>(PyLong_AsUnsignedLongLong(args[0]));
    int* counts_out = reinterpret_cast<int*>(PyLong_AsUnsignedLongLong(args[1]));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(PyLong_AsUnsignedLongLong(args[2]));
    if (PyErr_Occurred()) return nullptr;

    try {
        auto& ws = fastgs::get_workspace();
        fastgs::raster_count_metric_cached(ws, metric_map, counts_out, stream);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_fused_ssim_infer_raw(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "fused_ssim_infer_raw expects 6 arguments");
        return nullptr;
    }
    const int H = (int)PyLong_AsLong(args[0]);
    const int W = (int)PyLong_AsLong(args[1]);
    const float* img1 = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[2]));
    const float* img2 = reinterpret_cast<const float*>(PyLong_AsUnsignedLongLong(args[3]));
    float* ssim_map = reinterpret_cast<float*>(PyLong_AsUnsignedLongLong(args[4]));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(PyLong_AsUnsignedLongLong(args[5]));
    if (PyErr_Occurred()) return nullptr;

    fastgs::fused_ssim_infer_map(H, W, img1, img2, ssim_map, stream);
    Py_RETURN_NONE;
}

static PyMethodDef kMethods[] = {
    {"train_step_raw", (PyCFunction)py_train_step_raw, METH_FASTCALL, "Fused FastGS train step"},
    {"adam_step_raw", (PyCFunction)py_adam_step_raw, METH_FASTCALL, "Fused multi-tensor Adam"},
    {"render_infer_raw", (PyCFunction)py_render_infer_raw, METH_FASTCALL, "Fast inference forward"},
    {"count_metric_cached_raw", (PyCFunction)py_count_metric_cached_raw, METH_FASTCALL, "Cached metric count"},
    {"fused_ssim_infer_raw", (PyCFunction)py_fused_ssim_infer_raw, METH_FASTCALL, "Fast inference SSIM map"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_fastgs_cuda",
    "Ultra-fast pure CPython C-API bindings for FastGS CUDA kernels",
    -1,
    kMethods
};

} // namespace

PyMODINIT_FUNC PyInit__fastgs_cuda(void) {
    return PyModule_Create(&kModule);
}
