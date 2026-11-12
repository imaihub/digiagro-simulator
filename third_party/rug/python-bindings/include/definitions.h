#pragma once

#include "../../cuda/include/device_vector.h"
#include "../../cuda/include/definitions.h"

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>

extern char const* copy_memory_docstr;
extern char const* device_vector_docstr;
extern char const* rescale_float32_docstr;
extern char const* threshold_set_float32_docstr;
extern char const* heatmap_rgbhsv_lr1_docstr;
extern char const* heatmap_rgbhsv_lr2_docstr;
extern char const* segment_rgb_docstr;
extern char const* bounding_boxes_docstr;

PyObject* copy_memory(PyObject *, PyObject *args);
PyObject* device_vector(PyObject *, PyObject *args);
PyObject* rescale_float32(PyObject *, PyObject *args);
PyObject* outline(PyObject *, PyObject *args);
PyObject* threshold_set_float32(PyObject *, PyObject *args);
PyObject* heatmap_rgbhsv_lr1(PyObject *, PyObject *args);
PyObject* heatmap_rgbhsv_lr2(PyObject *, PyObject *args);
PyObject* heatmap_rgbhsv_binned_lr(PyObject *, PyObject *args);
PyObject* heatmap_rgbhsv_gmlvq(PyObject *, PyObject *args);
PyObject* heatmap_rgbhsv_hue(PyObject *, PyObject *args);
PyObject* segment_rgb(PyObject *, PyObject *args);
PyObject* segment_rgb_with_threshold_set(PyObject *, PyObject *args);
PyObject* segment_scalar_hue_range(PyObject *, PyObject *args);
PyObject* bounding_boxes(PyObject *, PyObject *args);
PyObject* feats_rgbhsv_cpu(PyObject *, PyObject *args);

PyObject* heatmap_rgb_alvq(PyObject *, PyObject *args);

void device_vector_capsule_destructor(PyObject* capsule);
PyObject* device_vector_capsule(size_t n_bytes);
DeviceVector* device_vector_from_capsule(PyObject* capsule);
PyObject* bbox_area_opening(PyObject *, PyObject *args);

void feats_rgbhsv_cpu_impl(cuda::rgb_u8_t* data, int n, float *out);
PyObject* component_attributes_data(PyObject *, PyObject *args);
PyObject* component_attributes(PyObject *, PyObject *args);