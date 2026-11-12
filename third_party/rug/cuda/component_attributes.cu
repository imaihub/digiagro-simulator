#include "include/component_attributes.h"
#include "include/common.cuh"
#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/reverse_iterator.h>
#include <thrust/tuple.h>

NAMESPACE_CUDA_BEGIN

constexpr uint8_t no_action = 0;
constexpr uint8_t merge_from_right = 1;
constexpr uint8_t discard = 2;
constexpr uint8_t finalize_singleton_and_discard = 3;

struct MergeOperator
{
  // returns attribute tuple
  __host__ __device__ __forceinline__
  auto operator()(index_t i) const
  {
    uint8_t flag = discard;
    uint32_t label = arrays.labels[i];

    bool right_diff = i == max_idx || arrays.labels[i + 1] != label;
    bool left_diff = i == 0 || arrays.labels[i - 1] != label;

    if (left_diff)
    {
      // case 1: singleton
      //   - finalize
      // case 2: not singleton, even index
      //   - merge from the right
      // case 3: not singleton, uneven index, label at +2 places to the right is different or +2 neighbor doesn't exist
      //   - merge from the right
      // case 4: not singleton, uneven index, label at +2 places to the right is the same
      //   - no action

      if (right_diff)
      {
        flag = finalize_singleton_and_discard;
      }
      else if ((i & 1) && i < max_idx - 1 && arrays.labels[i + 2] == label)
      {
        flag = no_action;
      }
      else
      {
        // label of right neighbor is the same and
        // i is even or i == max_idx - 1 or label of i + 2 different
        flag = merge_from_right;
      }
    }
    else if (right_diff)
    {
      // label of left neighbor is the same

      // case 1: not singleton, even index, labels at -2 places is the same
      //   - no action
      // case 2: not singleton, otherwise
      //   - merge to left (already set)

      if ((i & 1) == 0 && arrays.labels[i - 2] == label)
      {
        // i is even and label of i - 2 is the same
        flag = no_action;
      }

      // i is not even or label of i - 2 is different
    }
    else if ((i & 1) == 0)
    {
      flag = merge_from_right;
    }

    if (flag == merge_from_right)
    {
      index_t nA = arrays.area[i];
      index_t nB = arrays.area[i + 1];
      index_t nAB = nA + nB;

      float nAf = nA;
      float nBf = nB;
      float nABf = nAB;

      float M1A = arrays.hue_M1[i];
      float M1B = arrays.hue_M1[i + 1];
      float M2A = arrays.hue_M2[i];
      float M2B = arrays.hue_M2[i + 1];
      float M3A = arrays.hue_M3[i];
      float M3B = arrays.hue_M3[i + 1];

      float fracA = nAf / nABf;
      float fracB = nBf / nABf;
      float delta = M1B - M1A;
      float delta2 = delta * delta;
      float delta3 = delta2 * delta;

      return thrust::make_tuple(
        flag,
        arrays.labels[i],
        nAB,
        //frac_to * arrays.x_mu[i] + frac_from * arrays.x_mu[i + 1],
        fracA * arrays.x_mu[i] + fracB * arrays.x_mu[i + 1],
        fracA * arrays.y_mu[i] + fracB * arrays.y_mu[i + 1],
        max(arrays.x_max[i], arrays.x_max[i + 1]),
        M1A + delta * fracB,
        M2A + M2B + delta2 * fracA * nB,
        M3A + M3B + delta3 * (nAf * nBf * (nAf - nBf)) / (nABf * nABf) + 3 * delta * (nAf * M2B - nBf * M2A)/nABf);
        // frac_to * arrays.hue_M1[i] + frac_from * arrays.hue_M1[i + 1],
        // frac_to * arrays.hue_M2[i] + frac_from * arrays.hue_M2[i + 1],
        // frac_to * arrays.hue_M3[i] + frac_from * arrays.hue_M3[i + 1]);
        // min(arrays.x_min[i], arrays.x_min[i + 1]),
        // max(arrays.x_max[i], arrays.x_max[i + 1]),
        // min(arrays.y_min[i], arrays.y_min[i + 1]),
        // max(arrays.y_max[i], arrays.y_max[i + 1]));
    }

    return thrust::make_tuple(
      flag,
      arrays.labels[i],
      arrays.area[i],
      arrays.x_mu[i],
      arrays.y_mu[i],
      arrays.x_max[i],
      arrays.hue_M1[i],
      arrays.hue_M2[i],
      arrays.hue_M3[i]);
      
      // arrays.x_min[i],
      // arrays.x_max[i],
      // arrays.y_min[i],
      // arrays.y_max[i]);
  }

  AttributeArraysCUDA arrays;
  index_t max_idx;
};


struct InitFunctor
{
  __device__ __forceinline__
  void init(index_t i) const
  {
    index_t node = arrays.area[i]; 

    index_t x = node % width;
    index_t y = node / width;

    arrays.area[i] = 1; // area
    arrays.x_mu[i] = x;
    arrays.y_mu[i] = y;
    // arrays.x_min[i] = x;
    arrays.x_max[i] = x;
    // arrays.y_min[i] = y;
    // arrays.y_max[i] = y;

    rgb_r32_t rgb;
    rgb_r32_t hsv;

    // arrays.hue_M1[i] = 0;
    // arrays.hue_M2[i] = 1;
    // arrays.hue_M3[i] = 2;

    rgb_u8_to_rgbhsv(d_img[node], rgb, hsv);

    float hue = hsv[0];
    //float hue2 = hue * hue;
    arrays.hue_M1[i] = hue;
    arrays.hue_M2[i] = 0;
    arrays.hue_M3[i] = 0;

    // arrays.hue_M2[i] = hue2;
    // arrays.hue_M3[i] = hue2 * hue;
  }

  AttributeArraysCUDA arrays;
  rgb_u8_t* d_img;
  index_t width;
};

__global__
void init_attr(InitFunctor f, index_t n)
{
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  f.init(i);
}

void init(AttributeArraysCUDADoubleBuffer& attributes, index_t n_selected, rgb_u8_t* d_img)
{
  InitFunctor initFunctor;
  initFunctor.arrays = attributes.arrays_;
  initFunctor.width = attributes.width_;
  initFunctor.d_img = d_img;

  init_attr<<<(n_selected + 255)/256, 256>>>(initFunctor, n_selected);
}

auto input_iterator(AttributeArraysCUDADoubleBuffer& attributes, index_t n_selected)
{
  thrust::counting_iterator<index_t> counting(0);

  MergeOperator mergeOp;
  mergeOp.arrays = attributes.arrays_;
  mergeOp.max_idx = n_selected - 1;

  return thrust::make_transform_iterator(counting, mergeOp);
}

auto output_iterator(AttributeArraysCUDADoubleBuffer& attributes)
{
  return thrust::make_zip_iterator(thrust::make_tuple(
    thrust::make_discard_iterator(),
    attributes.arrays_aux_.labels,
    attributes.arrays_aux_.area,
    attributes.arrays_aux_.x_mu,      
    attributes.arrays_aux_.y_mu,
    // attributes.arrays_aux_.x_min,
    attributes.arrays_aux_.x_max,
    // attributes.arrays_aux_.y_min,
    // attributes.arrays_aux_.y_max,
    attributes.arrays_aux_.hue_M1,
    attributes.arrays_aux_.hue_M2,
    attributes.arrays_aux_.hue_M3));
}

struct Keep
{
  template <typename T>
  __device__ __forceinline__
  bool operator()(T const& tuple) const
  {
    return thrust::get<0>(tuple) < discard; 
  }
};

struct Finalize
{
  template <typename T>
  __device__ __forceinline__
  bool operator()(T const& tuple) const
  {
    return thrust::get<0>(tuple) == finalize_singleton_and_discard;
  }
};

template <typename ZipIter, typename index_t>
__global__
void interleave_attributes(ZipIter finalized, index_t n, AttributesInterleaved* d_ila)
{
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  d_ila[i].label = thrust::get<1>(finalized[i]);
  d_ila[i].area = thrust::get<2>(finalized[i]);
  d_ila[i].x_mu = thrust::get<3>(finalized[i]);
  d_ila[i].y_mu = thrust::get<4>(finalized[i]);
  d_ila[i].x_max = thrust::get<5>(finalized[i]);
  d_ila[i].hue_M1 = thrust::get<6>(finalized[i]);
  d_ila[i].hue_M2 = thrust::get<7>(finalized[i]);
  d_ila[i].hue_M3 = thrust::get<8>(finalized[i]);

  // d_ila[i].x_min = thrust::get<5>(finalized[i]);
  // d_ila[i].y_min = thrust::get<7>(finalized[i]);
  // d_ila[i].y_max = thrust::get<8>(finalized[i]);
}

AttributesInterleavedArray
component_attributes_after_labeling(AttributeArraysCUDADoubleBuffer& attributes, index_t n_selected, rgb_u8_t* d_img)
{
  init(attributes, n_selected, d_img);

  auto finalized = output_iterator(attributes) + n_selected;

  size_t n_aux_bytes;

  cub::DevicePartition::If(
    nullptr,
    n_aux_bytes,
    input_iterator(attributes, n_selected),
    output_iterator(attributes),
    thrust::make_reverse_iterator(finalized),
    thrust::make_discard_iterator(),
    attributes.d_n_selected_,
    (int)n_selected,
    Keep(),
    Finalize());   

  attributes.ensure_aux(n_aux_bytes);

  size_t n_ccs = 0;
  int tmp[2];

  while (n_selected > 0)
  {
    cub::DevicePartition::If(
      attributes.d_aux_,
      n_aux_bytes,
      input_iterator(attributes, n_selected),
      output_iterator(attributes),
      thrust::make_reverse_iterator(finalized),
      thrust::make_discard_iterator(),
      attributes.d_n_selected_,
      (int)n_selected,
      Keep(),
      Finalize());   

    cudaMemcpy(tmp, attributes.d_n_selected_, 2 * sizeof(int), cudaMemcpyDeviceToHost);

    n_selected = tmp[0];
    n_ccs += tmp[1];
    finalized -= tmp[1];
    //printf("%d %d\n", n_selected, n_ccs);

    attributes.swap_arrays();
  }

  AttributesInterleaved* d_ila;
  AttributesInterleaved* ila = new AttributesInterleaved[n_ccs];
  cudaMalloc(&d_ila, n_ccs * sizeof(AttributesInterleaved));

  interleave_attributes<<<(n_ccs + 255)/256, 256>>>(finalized, n_ccs, d_ila);
  cudaMemcpy(ila, d_ila, n_ccs * sizeof(AttributesInterleaved), cudaMemcpyDeviceToHost);
  
  //printf("%d %d %f %f\n", ila->label, ila->area, ila->x_mu, ila->y_mu);
  cudaFree(d_ila);

  return AttributesInterleavedArray({ila, n_ccs});
}

index_t sort_labels(uint8_t* d_bitmap, AttributeArraysCUDADoubleBuffer& attributes)
{
  index_t n = attributes.height_ * attributes.width_;

  // select labels of nodes in the threshold set

  size_t n_aux_bytes;
  cub::DeviceSelect::Flagged(nullptr, n_aux_bytes, attributes.arrays_aux_.labels, d_bitmap, attributes.arrays_.labels, attributes.d_n_selected_, n);
  attributes.ensure_aux(n_aux_bytes);
  cub::DeviceSelect::Flagged(attributes.d_aux_, n_aux_bytes, attributes.arrays_aux_.labels, d_bitmap, attributes.arrays_.labels, attributes.d_n_selected_, n);

  // select nodes in the threshold set

  int n_selected;
  thrust::counting_iterator<index_t> counting_iter(0);
  cub::DeviceSelect::Flagged(nullptr, n_aux_bytes, counting_iter, d_bitmap, attributes.arrays_.area, attributes.d_n_selected_, n);
  attributes.ensure_aux(n_aux_bytes);
  cub::DeviceSelect::Flagged(attributes.d_aux_, n_aux_bytes, counting_iter, d_bitmap, attributes.arrays_.area, attributes.d_n_selected_, n);
  cudaMemcpy(&n_selected, attributes.d_n_selected_, sizeof(int), cudaMemcpyDeviceToHost);

  // sort label and node pairs by label

  cub::DoubleBuffer<index_t> db_labels(attributes.arrays_.labels, attributes.arrays_aux_.labels);
  cub::DoubleBuffer<index_t> db_nodes(attributes.arrays_.area, attributes.arrays_aux_.area);

  cub::DeviceRadixSort::SortPairs(nullptr, n_aux_bytes, db_labels, db_nodes, n_selected);
  attributes.ensure_aux(n_aux_bytes);
  cub::DeviceRadixSort::SortPairs(attributes.d_aux_, n_aux_bytes, db_labels, db_nodes, n_selected);

  if (db_labels.selector)
  {
    attributes.swap_arrays();
  }

  return n_selected;
}

AttributesInterleavedArray
compute_attributes(AttributeArraysCUDADoubleBuffer& attributes, uint8_t* d_bitmap, rgb_u8_t* d_img)
{
  //index_t n = attributes.height_ * attributes.width_;

  label_connected_components_8N(
    d_bitmap,
    attributes.width_,
    attributes.height_,
    attributes.width_,
    attributes.arrays_aux_.labels,
    attributes.width_ * sizeof(index_t));

  index_t n_selected = sort_labels(d_bitmap, attributes);

  return component_attributes_after_labeling(attributes, n_selected, d_img);
}

NAMESPACE_CUDA_END