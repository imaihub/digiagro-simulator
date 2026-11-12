// Copyright (c) 2020, the YACCLAB contributors, as 
// shown by the AUTHORS file. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cstdint>
#include "include/definitions.h"

#define BLOCK_ROWS 16
#define BLOCK_COLS 16

namespace {
    template <typename value_t>
    struct BUFImage
    {
        static constexpr unsigned elem_size = sizeof(value_t);

        value_t* data;
        size_t line_stride;
        unsigned cols;
        unsigned rows;
    };

	// Only use it with unsigned numeric types
	template <typename T>
	__device__ __forceinline__ unsigned char HasBit(T bitmap, unsigned char pos) {
		return (bitmap >> pos) & 1;
	}

	// Returns the root index of the UFTree
	__device__ unsigned Find(const unsigned *s_buf, unsigned n) {
		while (s_buf[n] != n) {
			n = s_buf[n];
		}
		return n;
	}

	// Merges the UFTrees of a and b, linking one root to the other
	__device__ void Union(unsigned *s_buf, unsigned a, unsigned b) {

		bool done;

		do {

			a = Find(s_buf, a);
			b = Find(s_buf, b);

			if (a < b) {
				int old = atomicMin(s_buf + b, a);
				done = (old == b);
				b = old;
			}
			else if (b < a) {
				int old = atomicMin(s_buf + a, b);
				done = (old == a);
				a = old;
			}
			else {
				done = true;
			}

		} while (!done);

	}

	__global__ void InitLabeling(BUFImage<unsigned> labels) {
		unsigned row = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
		unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
		unsigned labels_index = row * (labels.line_stride / labels.elem_size) + col;

		if (row < labels.rows && col < labels.cols) {
			labels.data[labels_index] = labels_index;
		}
	}

	__global__ void Merge(const BUFImage<uint8_t> img, BUFImage<unsigned> labels) {

		unsigned row = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
		unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
		unsigned img_index = row * img.line_stride + col;
		unsigned labels_index = row * (labels.line_stride / labels.elem_size) + col;

		if (row < labels.rows && col < labels.cols) {

			unsigned P = 0;

			uint32_t buffer_int = 0;
			uint8_t* const buffer = reinterpret_cast<uint8_t*>(&buffer_int);

  		// Fixed: misaligned memory accesses

			buffer[0] = img.data[img_index];			

			if (col + 1 < img.cols) {
				buffer[1] = img.data[img_index + 1];
			}

			if (row + 1 < img.rows) {
				buffer[2] = img.data[img_index + img.line_stride/img.elem_size];

				if (col + 1 < img.cols) {
					buffer[3] = img.data[img_index + img.line_stride/img.elem_size + 1];
				}
			}

			if (buffer[0]) {
				P |= 0x777;
			}
			if (buffer[1]) {
				P |= (0x777 << 1);
			}
			if (buffer[2]) {
				P |= (0x777 << 4);
			}

			if (col == 0) {
				P &= 0xEEEE;
			}
			if (col + 1 >= img.cols) {
				P &= 0x3333;
			}
			else if (col + 2 >= img.cols) {
				P &= 0x7777;
			}

			if (row == 0) {
				P &= 0xFFF0;
			}
			if (row + 1 >= img.rows) {
				P &= 0xFF;
			}
			//else if (row + 2 >= img.rows) {
			//	P &= 0xFFF;
			//}

			// P is now ready to be used to find neighbour blocks (or it should be)
			// P value avoids range errors

			if (P > 0) {

				if (HasBit(P, 0) && img.data[img_index - img.line_stride - 1]) {
					Union(labels.data, labels_index, labels_index - 2 * (labels.line_stride / labels.elem_size) - 2);
				}

				if ((HasBit(P, 1) && img.data[img_index - img.line_stride]) || (HasBit(P, 2) && img.data[img_index + 1 - img.line_stride])) {
					Union(labels.data, labels_index, labels_index - 2 * (labels.line_stride / labels.elem_size));
				}

				if (HasBit(P, 3) && img.data[img_index + 2 - img.line_stride]) {
					Union(labels.data, labels_index, labels_index - 2 * (labels.line_stride / labels.elem_size) + 2);
				}

				if ((HasBit(P, 4) && img.data[img_index - 1]) || (HasBit(P, 8) && img.data[img_index + img.line_stride - 1])) {
					Union(labels.data, labels_index, labels_index - 2);
				}
			}
		}
	}

	__global__ void Compression(BUFImage<unsigned> labels) {

		unsigned row = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
		unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
		unsigned labels_index = row * (labels.line_stride / labels.elem_size) + col;

		if (row < labels.rows && col < labels.cols) {
			unsigned label = labels.data[labels_index];
			if (label < labels_index) {
				labels.data[labels_index] = Find(labels.data, label);
			}
		}
	}

    __device__
    constexpr unsigned relabel(unsigned label, unsigned line_item_step)
    {
        unsigned label_row = label / line_item_step;
        unsigned label_col = label % line_item_step;
        label = (label_row / 2) * ((line_item_step + 1) / 2) + (label_col / 2) + 1;

        return label;
    }
    
	__global__ void FinalLabeling(const BUFImage<uint8_t> img, BUFImage<unsigned> labels) {

		unsigned row = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
		unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
		unsigned labels_index = row * (labels.line_stride / labels.elem_size) + col;
		unsigned img_index = row * (img.line_stride / img.elem_size) + col;

		if (row < labels.rows && col < labels.cols) {

			//unsigned int label = labels[labels_index] + 1;
            unsigned int label = relabel(labels.data[labels_index], labels.line_stride / labels.elem_size);

			if (img.data[img_index])
				labels.data[labels_index] = label;
			else {
				labels.data[labels_index] = 0;
			}

			if (col + 1 < labels.cols) {
				if (img.data[img_index + 1])
					labels.data[labels_index + 1] = label;
				else {
					labels.data[labels_index + 1] = 0;
				}

				if (row + 1 < labels.rows) {
					if (img.data[img_index + img.line_stride + 1])
						labels.data[labels_index + (labels.line_stride / labels.elem_size) + 1] = label;
					else {
						labels.data[labels_index + (labels.line_stride / labels.elem_size) + 1] = 0;
					}
				}
			}

			if (row + 1 < labels.rows) {
				if (img.data[img_index + img.line_stride])
					labels.data[labels_index + (labels.line_stride / labels.elem_size)] = label;
				else {
					labels.data[labels_index + (labels.line_stride / labels.elem_size)] = 0;
				}
			}

		}

	}

}

class CudaBUF
{
private:
	dim3 grid_size_;
	dim3 block_size_;
    BUFImage<uint8_t> d_img_;
    BUFImage<uint32_t> d_img_labels_;

public:
	void PerformLabeling(uint8_t* img_data, unsigned cols, unsigned rows, size_t stride_img, uint32_t* labels, size_t stride_labels)
    {
        d_img_ = {img_data, stride_img, cols, rows};
        d_img_labels_ = {labels, stride_labels, cols, rows};

        grid_size_ = dim3((((d_img_.cols + 1) / 2) + BLOCK_COLS - 1) / BLOCK_COLS, (((d_img_.rows + 1) / 2) + BLOCK_ROWS - 1) / BLOCK_ROWS, 1);
		block_size_ = dim3(BLOCK_COLS, BLOCK_ROWS, 1);

		InitLabeling << <grid_size_, block_size_ >> > (d_img_labels_);
		Merge << <grid_size_, block_size_ >> > (d_img_, d_img_labels_);
		Compression << <grid_size_, block_size_ >> > (d_img_labels_);
		FinalLabeling << <grid_size_, block_size_ >> > (d_img_, d_img_labels_);
	}
};

NAMESPACE_CUDA_BEGIN

void label_connected_components_8N(uint8_t* img_data, uint32_t cols, uint32_t rows, size_t stride_img, uint32_t* labels, size_t stride_labels)
{
    CudaBUF buf;

    buf.PerformLabeling(img_data, cols, rows, stride_img, labels, stride_labels);
}

NAMESPACE_CUDA_END