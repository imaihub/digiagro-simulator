#include "include/definitions.h"

#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

static PyMethodDef methods[] =
{
  {"device_vector", device_vector,
    METH_VARARGS,
    device_vector_docstr},
  {"memcpy", copy_memory,
    METH_VARARGS,
    copy_memory_docstr},
  {"rescale_scalar", rescale_float32,
    METH_VARARGS,
    rescale_float32_docstr},
  {"outline", outline,
    METH_VARARGS,
    nullptr},
  {"threshold_set", threshold_set_float32,
    METH_VARARGS,
    threshold_set_float32_docstr},
  {"heatmap_rgbhsv_lr1", heatmap_rgbhsv_lr1,
    METH_VARARGS,
    heatmap_rgbhsv_lr1_docstr},
  {"heatmap_rgbhsv_lr2", heatmap_rgbhsv_lr2,
    METH_VARARGS,
    heatmap_rgbhsv_lr2_docstr},
  {"heatmap_rgbhsv_binned_lr", heatmap_rgbhsv_binned_lr,
    METH_VARARGS,
    nullptr},    
  {"heatmap_rgbhsv_gmlvq", heatmap_rgbhsv_gmlvq,
    METH_VARARGS,
    nullptr},
  {"heatmap_rgbhsv_hue", heatmap_rgbhsv_hue,
    METH_VARARGS,
    nullptr},          
  {"segment_rgb", segment_rgb,
    METH_VARARGS,
    segment_rgb_docstr},
  {"segment_rgb_with_threshold_set", segment_rgb_with_threshold_set,
    METH_VARARGS,
    nullptr},
  {"segment_scalar_hue_range", segment_scalar_hue_range,
    METH_VARARGS,
    nullptr},  
  {"bounding_boxes", bounding_boxes,
    METH_VARARGS,
    bounding_boxes_docstr},
  {"feats_rgbhsv_cpu", feats_rgbhsv_cpu,
    METH_VARARGS,
    nullptr},
  {"heatmap_rgb_alvq", heatmap_rgb_alvq,
    METH_VARARGS,
    nullptr},
  {"bbox_area_opening", bbox_area_opening,
    METH_VARARGS,
    nullptr},
  {"attributes_data", component_attributes_data,
    METH_VARARGS,
    nullptr},
  {"attributes", component_attributes,
    METH_VARARGS,
    nullptr},
    
  {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module =
{
  PyModuleDef_HEAD_INIT,
  "digiagro",
  NULL,
  -1,
  methods
};

PyMODINIT_FUNC
PyInit_digiagro(void)
{
  PyObject* ret = PyModule_Create(&module);
  import_array();
  return ret; 
}