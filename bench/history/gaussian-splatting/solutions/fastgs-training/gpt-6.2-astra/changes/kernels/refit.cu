#include <cuda_runtime.h>
#include "config.h"
#include "rasterizer_impl.h"
#define BLOCK_SIZE (BLOCK_X*BLOCK_Y)
#include "appearance.cuh"

#include "score.cuh"
