#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

typedef struct FastSceneCtx {
    int N;
    int K;
    int use_feat_bank;
    int in_dim_opa;
    int in_dim_cov;
    int in_dim_col;

    uint64_t anchor_pos_ptr;
    uint64_t anchor_feat_ptr;
    uint64_t anchor_cov3d_ptr;
    uint64_t anchor_scale3_ptr;
    uint64_t all_xyz_ptr;
    uint64_t mlp_params_ptr;

    uint64_t vis_mask_ptr;
    uint64_t block_counts_ptr;
    uint64_t block_offsets_ptr;
    uint64_t vis_indices_ptr;
    uint64_t d_num_vis_ptr;
    uint64_t d_num_rendered_ptr;

    uint64_t packed_gauss_ptr;
    uint64_t depths_ptr;
    uint64_t rects_ptr;
    uint64_t tile_masks_ptr;
    uint64_t local_tile_offs_ptr;
    uint64_t chunk_tiles_ptr;
    uint64_t chunk_scount_ptr;
    uint64_t chunk_tile_offsets_ptr;

    int binning_capacity;
    uint64_t keys_unsorted_ptr;
    uint64_t keys_sorted_ptr;
    uint64_t vals_unsorted_ptr;
    uint64_t vals_sorted_ptr;
    uint64_t sort_temp_ptr;
    size_t sort_temp_capacity;

    int ranges_capacity;
    uint64_t ranges_ptr;
} FastSceneCtx;

extern int fast_scaffold_ping(int x);

extern void fast_precompute_scene_cuda(
    int N, int K,
    uint64_t anchor_ptr,
    uint64_t raw_scaling_ptr,
    uint64_t raw_rot_ptr,
    uint64_t offsets_ptr,
    uint64_t out_cov3d_ptr,
    uint64_t out_scale3_ptr,
    uint64_t out_all_xyz_ptr,
    uint64_t stream_ptr);

extern void fast_ctx_prefilter(
    const FastSceneCtx* ctx,
    float scale_modifier,
    uint64_t viewmatrix_ptr,
    uint64_t projmatrix_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    uint64_t stream_ptr);

extern void fast_ctx_compact_external_mask(
    const FastSceneCtx* ctx,
    uint64_t ext_vis_mask_ptr,
    uint64_t stream_ptr);

extern size_t fast_query_sort_temp_bytes(int max_instances, int max_tiles);

extern int fast_ctx_bin_and_render(
    const FastSceneCtx* ctx,
    int num_rendered,
    int W, int H,
    uint64_t bg_color_ptr,
    uint64_t out_color_ptr,
    uint64_t stream_ptr);

extern int fast_ctx_fused_render(
    const FastSceneCtx* ctx,
    uint64_t app_bias_shift_ptr,
    float scale_modifier,
    uint64_t viewmatrix_ptr,
    uint64_t projmatrix_ptr,
    uint64_t campos_ptr,
    int W, int H,
    float tan_fovx, float tan_fovy,
    uint64_t bg_color_ptr,
    uint64_t out_color_ptr,
    uint64_t stream_ptr);

static const char* CAPSULE_NAME = "FastSceneCtx";

static void ctx_destructor(PyObject* cap) {
    FastSceneCtx* ctx = (FastSceneCtx*)PyCapsule_GetPointer(cap, CAPSULE_NAME);
    if (ctx) {
        free(ctx);
    }
}

static inline FastSceneCtx* get_ctx(PyObject* cap) {
    return (FastSceneCtx*)PyCapsule_GetPointer(cap, CAPSULE_NAME);
}

static inline uint64_t as_u64(PyObject* o) {
    return (uint64_t)PyLong_AsUnsignedLongLong(o);
}

static inline int as_int(PyObject* o) {
    return (int)PyLong_AsLong(o);
}

static inline float as_f32(PyObject* o) {
    return (float)PyFloat_AsDouble(o);
}

static PyObject* py_ping(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1) {
        PyErr_SetString(PyExc_TypeError, "ping expects 1 arg");
        return NULL;
    }
    return PyLong_FromLong((long)fast_scaffold_ping(as_int(args[0])));
}

static PyObject* py_precompute_scene(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 10) {
        PyErr_SetString(PyExc_TypeError, "precompute_scene expects 10 args");
        return NULL;
    }
    fast_precompute_scene_cuda(
        as_int(args[0]), as_int(args[1]),
        as_u64(args[2]), as_u64(args[3]), as_u64(args[4]), as_u64(args[5]),
        as_u64(args[6]), as_u64(args[7]), as_u64(args[8]), as_u64(args[9]));
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject* py_create_ctx(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 26) {
        PyErr_SetString(PyExc_TypeError, "create_ctx expects 26 args");
        return NULL;
    }
    FastSceneCtx* ctx = (FastSceneCtx*)calloc(1, sizeof(FastSceneCtx));
    if (!ctx) return PyErr_NoMemory();

    ctx->N = as_int(args[0]);
    ctx->K = as_int(args[1]);
    ctx->use_feat_bank = as_int(args[2]);
    ctx->in_dim_opa = as_int(args[3]);
    ctx->in_dim_cov = as_int(args[4]);
    ctx->in_dim_col = as_int(args[5]);

    ctx->anchor_pos_ptr = as_u64(args[6]);
    ctx->anchor_feat_ptr = as_u64(args[7]);
    ctx->anchor_cov3d_ptr = as_u64(args[8]);
    ctx->anchor_scale3_ptr = as_u64(args[9]);
    ctx->all_xyz_ptr = as_u64(args[10]);
    ctx->mlp_params_ptr = as_u64(args[11]);

    ctx->vis_mask_ptr = as_u64(args[12]);
    ctx->block_counts_ptr = as_u64(args[13]);
    ctx->block_offsets_ptr = as_u64(args[14]);
    ctx->vis_indices_ptr = as_u64(args[15]);
    ctx->d_num_vis_ptr = as_u64(args[16]);
    ctx->d_num_rendered_ptr = as_u64(args[17]);

    ctx->packed_gauss_ptr = as_u64(args[18]);
    ctx->depths_ptr = as_u64(args[19]);
    ctx->rects_ptr = as_u64(args[20]);
    ctx->tile_masks_ptr = as_u64(args[21]);
    ctx->local_tile_offs_ptr = as_u64(args[22]);
    ctx->chunk_tiles_ptr = as_u64(args[23]);
    ctx->chunk_scount_ptr = as_u64(args[24]);
    ctx->chunk_tile_offsets_ptr = as_u64(args[25]);

    if (PyErr_Occurred()) {
        free(ctx);
        return NULL;
    }
    return PyCapsule_New(ctx, CAPSULE_NAME, ctx_destructor);
}

static PyObject* py_set_binning(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 8) {
        PyErr_SetString(PyExc_TypeError, "set_binning expects 8 args");
        return NULL;
    }
    FastSceneCtx* ctx = get_ctx(args[0]);
    if (!ctx) return NULL;
    ctx->binning_capacity = as_int(args[1]);
    ctx->keys_unsorted_ptr = as_u64(args[2]);
    ctx->keys_sorted_ptr = as_u64(args[3]);
    ctx->vals_unsorted_ptr = as_u64(args[4]);
    ctx->vals_sorted_ptr = as_u64(args[5]);
    ctx->sort_temp_ptr = as_u64(args[6]);
    ctx->sort_temp_capacity = (size_t)as_u64(args[7]);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject* py_set_ranges(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "set_ranges expects 3 args");
        return NULL;
    }
    FastSceneCtx* ctx = get_ctx(args[0]);
    if (!ctx) return NULL;
    ctx->ranges_capacity = as_int(args[1]);
    ctx->ranges_ptr = as_u64(args[2]);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject* py_query_sort_temp(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "query_sort_temp expects 2 args");
        return NULL;
    }
    size_t b = fast_query_sort_temp_bytes(as_int(args[0]), as_int(args[1]));
    return PyLong_FromUnsignedLongLong((unsigned long long)b);
}

static PyObject* py_prefilter(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 9) {
        PyErr_SetString(PyExc_TypeError, "prefilter expects 9 args");
        return NULL;
    }
    FastSceneCtx* ctx = get_ctx(args[0]);
    if (!ctx) return NULL;
    fast_ctx_prefilter(
        ctx,
        as_f32(args[1]),
        as_u64(args[2]), as_u64(args[3]),
        as_int(args[4]), as_int(args[5]),
        as_f32(args[6]), as_f32(args[7]),
        as_u64(args[8]));
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject* py_compact_mask(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "compact_mask expects 3 args");
        return NULL;
    }
    FastSceneCtx* ctx = get_ctx(args[0]);
    if (!ctx) return NULL;
    fast_ctx_compact_external_mask(ctx, as_u64(args[1]), as_u64(args[2]));
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject* py_fused_render(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 13) {
        PyErr_SetString(PyExc_TypeError, "fused_render expects 13 args");
        return NULL;
    }
    FastSceneCtx* ctx = get_ctx(args[0]);
    if (!ctx) return NULL;
    int res = fast_ctx_fused_render(
        ctx,
        as_u64(args[1]),
        as_f32(args[2]),
        as_u64(args[3]), as_u64(args[4]), as_u64(args[5]),
        as_int(args[6]), as_int(args[7]),
        as_f32(args[8]), as_f32(args[9]),
        as_u64(args[10]), as_u64(args[11]),
        as_u64(args[12]));
    if (PyErr_Occurred()) return NULL;
    return PyLong_FromLong((long)res);
}

static PyObject* py_bin_and_render(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) {
        PyErr_SetString(PyExc_TypeError, "bin_and_render expects 7 args");
        return NULL;
    }
    FastSceneCtx* ctx = get_ctx(args[0]);
    if (!ctx) return NULL;
    int res = fast_ctx_bin_and_render(
        ctx,
        as_int(args[1]),
        as_int(args[2]), as_int(args[3]),
        as_u64(args[4]), as_u64(args[5]),
        as_u64(args[6]));
    if (PyErr_Occurred()) return NULL;
    return PyLong_FromLong((long)res);
}

static PyMethodDef FastMethods[] = {
    {"ping", (PyCFunction)py_ping, METH_FASTCALL, NULL},
    {"precompute_scene", (PyCFunction)py_precompute_scene, METH_FASTCALL, NULL},
    {"create_ctx", (PyCFunction)py_create_ctx, METH_FASTCALL, NULL},
    {"set_binning", (PyCFunction)py_set_binning, METH_FASTCALL, NULL},
    {"set_ranges", (PyCFunction)py_set_ranges, METH_FASTCALL, NULL},
    {"query_sort_temp", (PyCFunction)py_query_sort_temp, METH_FASTCALL, NULL},
    {"prefilter", (PyCFunction)py_prefilter, METH_FASTCALL, NULL},
    {"compact_mask", (PyCFunction)py_compact_mask, METH_FASTCALL, NULL},
    {"fused_render", (PyCFunction)py_fused_render, METH_FASTCALL, NULL},
    {"bin_and_render", (PyCFunction)py_bin_and_render, METH_FASTCALL, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fast_module = {
    PyModuleDef_HEAD_INIT,
    "_fast_scaffold",
    NULL,
    -1,
    FastMethods
};

PyMODINIT_FUNC PyInit__fast_scaffold(void) {
    return PyModule_Create(&fast_module);
}
