#pragma once

#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>

#define NAMESPACE_CUDA_BEGIN namespace cuda {
#define NAMESPACE_CUDA_END }

NAMESPACE_CUDA_BEGIN

template <typename index_t>
struct BoundingBox
{
  index_t x_min;
  index_t x_max;
  index_t y_min;
  index_t y_max;
};  

using rgb_u8_t = uint8_t[3];
using rgb_r32_t = float[3];
using bb_t = BoundingBox<uint32_t>;
using index_t = uint32_t;

template <typename item_t>
inline item_t* cuda_new(size_t n_items)
{
  item_t* addr = nullptr;
  cudaError_t err = cudaMalloc(&addr, n_items * sizeof(item_t));
  assert(err == 0);
  return addr;
}

constexpr size_t block_len = 256;
constexpr size_t n_blocks(size_t n)
{
  size_t ret = n / block_len;
  
  if (n % block_len)
  {
    ++ret;
  }

  return ret;
}

static constexpr size_t max_connected_components_8N(size_t width, size_t height)
{
  return ((width + 1) / 2) * ((height + 1) / 2);
}

void rescale_float32(float* img, int width, int height, float* out, int out_width, int out_height, bool use_super_sampling);
void outline(uint8_t* img, int width, int height, float* outline, int width_small, int height_small, float* outline_small);
void threshold_set_float32(float* img, int n, float threshold, uint8_t* binary_img, bool negate);
void heatmap_rgbhsv_lr1(rgb_u8_t* data, int n, float* stats, float* coeffs, float *heatmap);
void heatmap_rgbhsv_lr2(rgb_u8_t* data, int n, float* stats, float* coeffs, float *heatmap);
void heatmap_rgbhsv_binned_lr(rgb_u8_t* data, int n, float* coeffs, int n_bins_per_coef, float *heatmap);
void segment_rgb(rgb_u8_t* data, int n, float *heatmap, float threshold);
void segment_rgb_with_threshold_set(rgb_u8_t* data, int n, float *heatmap, uint8_t* threshold_set);
void segment_scalar_hue_range(rgb_u8_t* data, int n, float *scalar, float scalar_threshold, float hue_min, float hue_max);
void heatmap_rgbhsv_gmlvq(rgb_u8_t* data, int n, float* mat, float* protos, float* stats, float* heatmap);
void heatmap_rgbhsv_hue(rgb_u8_t* data, int n, float* heatmap);

void heatmap_rgb_alvq(rgb_u8_t* data, int n, float* mat, float* protos, float* stats, float* heatmap);

void label_connected_components_8N(uint8_t* img_data, uint32_t cols, uint32_t rows, size_t stride_img, uint32_t* labels, size_t stride_labels);
size_t bounding_boxes_packed(uint8_t* d_img, uint32_t width, uint32_t height, bb_t* d_bbs_packed);
void bounding_boxes(uint8_t* d_img, uint32_t width, uint32_t height, bb_t* d_bbs, uint32_t* d_labels);
void bbox_area_opening(uint8_t* d_img, uint32_t width, uint32_t height, uint32_t lambda);

NAMESPACE_CUDA_END