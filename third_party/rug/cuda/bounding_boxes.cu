#include "include/definitions.h"
#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>

NAMESPACE_CUDA_BEGIN

namespace
{
  using bool_t = uint8_t;
  using index_t = uint32_t;

  constexpr index_t index_max = 0xFFFFFFFF;
  constexpr index_t index_min = 0;

  struct IsRoot
  {
    bb_t* bbs;

    __device__ __forceinline__
    bool_t operator()(index_t i) const
    {
      return bbs[i].x_min != index_max;
    }
  };

  __global__
  void init_bbs(index_t n, bb_t* rects)
  {
    index_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n)
    {
        return;
    }

    rects[i] = {index_max, index_min, index_max, index_min};
  }
  
  // refactor
  __global__
  void determine_bbs(uint8_t* img, index_t n, index_t width, index_t height, bb_t* rects, index_t* labels)
  {
    index_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n)
    {
        return;
    }


    index_t root = labels[i];

    if (root == 0) return;

    index_t y = i / width;
    index_t x = i % width;

    --root;

    if (x == 0 || !img[i - 1])
    {
      atomicMin(&rects[root].x_min, x);
    }

    if (x == width - 1 || !img[i + 1]);
    {
      atomicMax(&rects[root].x_max, x);
    }

    if (y == 0 || !img[i - width])
    {
      atomicMin(&rects[root].y_min, y);
    }

    if (y == height - 1 || !img[i + width])
    {
      atomicMax(&rects[root].y_max, y);
    }        
  }

  struct BoundingBoxes
  {
    void pack_bbs(index_t max_cc_count)
    {
      size_t temp_storage_bytes;
      uint8_t* tmp;
      thrust::counting_iterator<index_t> counting_it(0);
      thrust::transform_iterator<IsRoot, thrust::counting_iterator<index_t>> selected_bbs(counting_it, IsRoot({d_bbs_}));

      cub::DeviceSelect::Flagged(nullptr, temp_storage_bytes, d_bbs_, selected_bbs, d_bbs_packed_, d_n_packed_, max_cc_count);
      cudaMalloc(&tmp, temp_storage_bytes);
      cub::DeviceSelect::Flagged(tmp, temp_storage_bytes, d_bbs_, selected_bbs, d_bbs_packed_, d_n_packed_, max_cc_count);
      cudaFree(tmp);      
      cudaMemcpy(&n_packed_, d_n_packed_, sizeof(index_t), cudaMemcpyDeviceToHost);
    }
  
    void compute(index_t max_cc_count)
    {
      label_connected_components_8N(d_img_, width_, height_, width_, d_labels_, width_ * sizeof(index_t));
      init_bbs<<<n_blocks(max_cc_count), block_len>>>(max_cc_count, d_bbs_);
      determine_bbs<<<n_blocks(n_), block_len>>>(d_img_, n_, width_, height_, d_bbs_, d_labels_);
    }

    index_t compute_packed(index_t max_cc_count)
    {
      compute(max_cc_count);
      pack_bbs(max_cc_count);

      return n_packed_;
    }    

    bool_t* d_img_;
    bb_t* d_bbs_;
    bb_t* d_bbs_packed_;
    index_t* d_labels_;
    index_t* d_n_packed_;
    index_t width_;
    index_t height_;
    index_t n_;
    index_t n_packed_ = 0;
  };
}

size_t bounding_boxes_packed(uint8_t* d_img, uint32_t width, uint32_t height, bb_t* d_bbs_packed)
{  
  index_t n = width * height;
  index_t max_cc_count = max_connected_components_8N(width, height);

  bb_t* d_bbs = cuda_new<bb_t>(max_cc_count);
  index_t* d_labels = cuda_new<index_t>(n + 1);
  index_t* d_n_packed = d_labels + n;

  BoundingBoxes bbs_struct = {d_img, d_bbs, d_bbs_packed, d_labels, d_n_packed, width, height, n};

  index_t n_ccs = bbs_struct.compute_packed(max_cc_count);

  cudaFree(d_labels);
  cudaFree(d_bbs);

  return n_ccs;
}

void bounding_boxes(uint8_t* d_img, uint32_t width, uint32_t height, bb_t* d_bbs, index_t* d_labels)
{  
  index_t n = width * height;
  index_t max_cc_count = max_connected_components_8N(width, height);

  BoundingBoxes bbs_struct = {d_img, d_bbs, nullptr, d_labels, nullptr, width, height, n};

  bbs_struct.compute(max_cc_count);
}

__global__
void remove_small_bounding_boxes_kernel(bb_t* d_bbs, index_t n, index_t lambda)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  if (d_bbs[i].x_min == index_max)
  {
    return;
  }

  index_t width = (d_bbs[i].x_max - d_bbs[i].x_min) + 1;
  index_t height = (d_bbs[i].y_max - d_bbs[i].y_min) + 1;
  index_t size = width * height;

  if (size < lambda)
  {
    d_bbs[i].x_min = index_max;
  }
}

__global__
void remove_small_connected_components_kernel(uint8_t* d_img, bb_t* d_bbs, index_t* d_labels, index_t n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  if (d_img[i] == 0)
  {
    return;
  }

  if (d_bbs[d_labels[i] - 1].x_min == index_max)
  {
    d_img[i] = 0;
  }
}

void bbox_area_opening(uint8_t* d_img, uint32_t width, uint32_t height, index_t lambda)
{
  index_t n = width * height;
  index_t max_cc_count = max_connected_components_8N(width, height);

  bb_t* d_bbs = cuda_new<bb_t>(max_cc_count);
  index_t* d_labels = cuda_new<index_t>(n);

  bounding_boxes(d_img, width, height, d_bbs, d_labels);
  remove_small_bounding_boxes_kernel<<<n_blocks(max_cc_count), block_len>>>(d_bbs, max_cc_count, lambda);
  remove_small_connected_components_kernel<<<n_blocks(n), block_len>>>(d_img, d_bbs, d_labels, n);

  cudaFree(d_bbs);
  cudaFree(d_labels);
}

NAMESPACE_CUDA_END