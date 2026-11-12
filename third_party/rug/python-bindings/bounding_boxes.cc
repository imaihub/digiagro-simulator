#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include "../cuda/include/definitions.h"

char const* bounding_boxes_docstr =
"Compute bounding boxes of a threshold set.\n"
"The device vector containing bounding boxes requires as most (width + 1)/2 * (height + 1)/2 * 16 bytes.\n"
"\n"
"Arguments:\n"
"  logger\n"
"  img      -- device vector containing booleans, stored as uint8\n"
"  width    -- image width\n"
"  height   -- image height\n"
"  bbs      -- device vector containing bounding boxes, stored as 4x uint32\n"
"\n"
"Returns:\n"
"  bb_count -- number of bounding boxes";

PyObject*
bounding_boxes(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_bin;
  size_t arg_width;
  size_t arg_height;
  PyObject *arg_capsule_bbs;

  if (!PyArg_ParseTuple(args, "OOnnO", &arg_logger, &arg_capsule_bin, &arg_width, &arg_height, &arg_capsule_bbs))
  {
      return NULL;
  }

  DeviceVector* bin = device_vector_from_capsule(arg_capsule_bin);
  DeviceVector* bbs = device_vector_from_capsule(arg_capsule_bbs);

  if (bin == nullptr || bbs == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }
    
  size_t n_ccs = cuda::bounding_boxes_packed(bin->ptr<uint8_t>(), arg_width, arg_height, bbs->ptr<cuda::bb_t>());  

  return PyLong_FromSize_t(n_ccs);
}

PyObject*
bbox_area_opening(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_bin;
  size_t arg_width;
  size_t arg_height;
  size_t arg_lambda;

  if (!PyArg_ParseTuple(args, "OOnnn", &arg_logger, &arg_capsule_bin, &arg_width, &arg_height, &arg_lambda))
  {
      return NULL;
  }

  DeviceVector* bin = device_vector_from_capsule(arg_capsule_bin);

  if (bin == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }
    
  cuda::bbox_area_opening(bin->ptr<uint8_t>(), arg_width, arg_height, arg_lambda);  

  Py_INCREF(Py_None);
  return Py_None;
}