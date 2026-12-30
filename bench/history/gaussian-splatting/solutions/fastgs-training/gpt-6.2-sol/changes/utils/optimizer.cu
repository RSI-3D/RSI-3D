#include <cuda_runtime.h>

namespace {

constexpr int block_size = 256;
constexpr int max_tensors = 8;

struct AdamTensor {
    float* parameter;
    const float* gradient;
    float* first_moment;
    float* second_moment;
    int elements;
    float step_size;
    float correction;
    float epsilon;
};

struct AdamBatch {
    AdamTensor tensors[max_tensors];
    int end_block[max_tensors];
};

__global__ void update_adam(AdamBatch batch)
{
    int group = 0;
    while (int(blockIdx.x) >= batch.end_block[group])
        ++group;
    const AdamTensor tensor = batch.tensors[group];
    const int first_block = group ? batch.end_block[group - 1] : 0;
    const int index = (int(blockIdx.x) - first_block) * block_size + threadIdx.x;
    if (index >= tensor.elements)
        return;
    const float grad = tensor.gradient[index];
    const float old_first = tensor.first_moment[index];
    const float old_second = tensor.second_moment[index];
    const float first = fmaf(0.1f, __fsub_rn(grad, old_first), old_first);
    const float second = fmaf(__fmul_rn(grad, grad), 0.001f, __fmul_rn(old_second, 0.999f));
    const float denominator = __fadd_rn(__fdiv_rn(__fsqrt_rn(second), tensor.correction), tensor.epsilon);
    tensor.parameter[index] = fmaf(tensor.step_size, __fdiv_rn(first, denominator), tensor.parameter[index]);
    tensor.first_moment[index] = first;
    tensor.second_moment[index] = second;
}

} // namespace

extern "C" int fastgs_adam(const AdamTensor* tensors, int size, cudaStream_t stream)
{
    if (size > max_tensors || size < 0)
        return cudaErrorInvalidValue;
    AdamBatch batch{};
    int blocks = 0;
    for (int i = 0; i < size; ++i) {
        batch.tensors[i] = tensors[i];
        blocks += (tensors[i].elements + block_size - 1) / block_size;
        batch.end_block[i] = blocks;
    }
    if (blocks)
        update_adam<<<blocks, block_size, 0, stream>>>(batch);
    return cudaPeekAtLastError();
}
