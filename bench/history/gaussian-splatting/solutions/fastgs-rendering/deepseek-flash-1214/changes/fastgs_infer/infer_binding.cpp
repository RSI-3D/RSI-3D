#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include <cuda_runtime_api.h>
#include <torch/extension.h>

#include "infer_ops.h"

namespace
{
	char* resize_buffer(torch::Tensor& buffer, size_t bytes)
	{
		const size_t capacity = static_cast<size_t>(buffer.numel());
		if (bytes > capacity)
		{
			const size_t grown = std::max(
				bytes, capacity + capacity / 2 + 4096);
			buffer.resize_({static_cast<long long>(grown)});
		}
		return reinterpret_cast<char*>(buffer.data_ptr());
	}
}

torch::Tensor fastgs_infer(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& base_rgb,
	const torch::Tensor& sh_coeff,
	const torch::Tensor& opacities,
	const torch::Tensor& cov3D,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const torch::Tensor& campos,
	float mult,
	float tan_fovx,
	float tan_fovy,
	int image_height,
	int image_width,
	int sh_degree)
{
	const int point_count = static_cast<int>(means3D.size(0));

	auto output = torch::empty(
		{3, image_height, image_width},
		background.options().dtype(torch::kFloat32));
	const auto byte_options = background.options().dtype(torch::kUInt8);
	torch::Tensor geometry_buffer = torch::empty({0}, byte_options);
	torch::Tensor binning_buffer = torch::empty({0}, byte_options);
	torch::Tensor image_buffer = torch::empty({0}, byte_options);

	const auto geometry_func = [&](size_t bytes) -> char* {
		return resize_buffer(geometry_buffer, bytes);
	};
	const auto binning_func = [&](size_t bytes) -> char* {
		return resize_buffer(binning_buffer, bytes);
	};
	const auto image_func = [&](size_t bytes) -> char* {
		return resize_buffer(image_buffer, bytes);
	};

	launch_fastgs_infer(
		point_count,
		sh_degree,
		background.data_ptr<float>(),
		image_width,
		image_height,
		means3D.data_ptr<float>(),
		base_rgb.data_ptr<float>(),
		reinterpret_cast<const uint16_t*>(sh_coeff.data_ptr()),
		opacities.data_ptr<float>(),
		cov3D.data_ptr<float>(),
		viewmatrix.data_ptr<float>(),
		projmatrix.data_ptr<float>(),
		campos.data_ptr<float>(),
		mult,
		tan_fovx,
		tan_fovy,
		output.data_ptr<float>(),
		geometry_func,
		binning_func,
		image_func);

	return output;
}

PYBIND11_MODULE(_fastgs_infer, module)
{
	module.def("fastgs_infer", &fastgs_infer, "Inference-only FastGS renderer");
}
