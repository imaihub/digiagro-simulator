#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include "../cuda/include/definitions.h"

char const* threshold_set_float32_docstr =
"Per pixel, determine if the value is above the threshold, and store as a binary image.\n"
"\n"
"Arguments:\n"
"  logger    --\n"
"  img       -- device vector containing scalars, stored as float32\n"
"  n         -- pixel count\n"
"  bin       -- device vector containing booleans, stored as uint8\n"
"  threshold -- float32\n"
"  negate    -- negate resulting booleans\n";

PyObject*
threshold_set_float32(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_heatmap;
  PyObject *arg_capsule_bin;
  float arg_threshold;
  size_t arg_n;
  int arg_negate;

  if (!PyArg_ParseTuple(args, "OOnfOp", &arg_logger, &arg_capsule_heatmap, &arg_n, &arg_threshold, &arg_capsule_bin, &arg_negate))
  {
      return NULL;
  }

  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);
  DeviceVector* bin = device_vector_from_capsule(arg_capsule_bin);

  if (heatmap == nullptr || bin == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::threshold_set_float32(heatmap->ptr<float>(), arg_n, arg_threshold, bin->ptr<uint8_t>(), arg_negate);

  Py_INCREF(Py_None);
  return Py_None;    
}