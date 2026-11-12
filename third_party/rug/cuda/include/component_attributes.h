#include "definitions.h"
#include <utility>

NAMESPACE_CUDA_BEGIN

struct AttributesInterleaved
{
  index_t label;
  index_t area;
  float x_mu;
  float y_mu;
  // index_t x_min;
  index_t x_max;
  // index_t y_min;
  // index_t y_max;
  float hue_M1;
  float hue_M2;
  float hue_M3;
};

struct AttributesInterleavedArray
{
  AttributesInterleaved* ila_;
  size_t length_;
};

struct AttributeArraysCUDA
{
  inline void allocate(size_t n)
  {
    cudaMalloc(&labels, n * sizeof(*labels));
    cudaMalloc(&area, n * sizeof(*area));
    cudaMalloc(&x_mu, n * sizeof(*x_mu));
    cudaMalloc(&y_mu, n * sizeof(*y_mu));
    // cudaMalloc(&x_min, n * sizeof(*x_min));
    cudaMalloc(&x_max, n * sizeof(*x_max));
    // cudaMalloc(&y_min, n * sizeof(*y_min));
    // cudaMalloc(&y_max, n * sizeof(*y_max));
    cudaMalloc(&hue_M1, n * sizeof(*hue_M1));
    cudaMalloc(&hue_M2, n * sizeof(*hue_M2));
    cudaMalloc(&hue_M3, n * sizeof(*hue_M3));
  }

  inline void free()
  {
    cudaFree(labels);
    cudaFree(area);
    cudaFree(x_mu);
    cudaFree(y_mu);
    // cudaFree(x_min);
    cudaFree(x_max);
    // cudaFree(y_min);
    // cudaFree(y_max);
    cudaFree(hue_M1);
    cudaFree(hue_M2);
    cudaFree(hue_M3);
  }

  index_t* labels = nullptr;
  index_t* area = nullptr;
  float* x_mu = nullptr;
  float* y_mu = nullptr;
  // index_t* x_min = nullptr;
  index_t* x_max = nullptr;
  // index_t* y_min = nullptr;
  // index_t* y_max = nullptr;
  float* hue_M1 = nullptr;
  float* hue_M2 = nullptr;
  float* hue_M3 = nullptr;
};


struct AttributeArraysCUDADoubleBuffer
{
  AttributeArraysCUDADoubleBuffer(index_t width, index_t height) :
    width_(width),
    height_(height)
  {
    index_t n = width * height;
    arrays_.allocate(n);
    arrays_aux_.allocate(n);
    cudaMalloc(&d_n_selected_, 2 * sizeof(int));
  }

  ~AttributeArraysCUDADoubleBuffer()
  {
    arrays_.free();
    arrays_aux_.free();
    cudaFree(d_n_selected_);
    cudaFree(d_aux_);
  }

  inline void ensure_aux(size_t n_bytes)
  {
    if (n_bytes > bytes_aux_)
    {
      cudaFree(d_aux_);
      cudaMalloc(&d_aux_, n_bytes);
      bytes_aux_ = n_bytes;
    }
  }

  inline void swap_arrays()
  {
    std::swap(arrays_, arrays_aux_);
  }

  AttributeArraysCUDA arrays_;
  AttributeArraysCUDA arrays_aux_;

  index_t width_;
  index_t height_;  

  int* d_n_selected_ = nullptr;
  int* d_aux_ = nullptr;
  size_t bytes_aux_ = 0;
};

AttributesInterleavedArray
compute_attributes(AttributeArraysCUDADoubleBuffer& attributes, uint8_t* d_bitmap, rgb_u8_t* d_img);

NAMESPACE_CUDA_END
