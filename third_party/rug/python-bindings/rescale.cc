#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include "../cuda/include/definitions.h"
#include <npp.h>

char const* rescale_float32_docstr =
"Rescale a scalar image.\n"
"\n"
"Arguments:\n"
"  logger             --\n"
"  img                -- in device vector containing float32 values \n"
"  width              -- in image width\n"
"  height             -- in image height\n"
"  out                -- out device vector containing float32 values \n"
"  width_out          -- out image width\n"
"  height_out         -- out image height\n"
"  use_super_sampling -- boolean";

PyObject*
rescale_float32(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule;
  PyObject *arg_capsule_out;
  size_t arg_width;
  size_t arg_height;
  size_t arg_width_out;
  size_t arg_height_out;
  bool arg_use_super_sampling;

  if (!PyArg_ParseTuple(args, "OOnnOnnp", &arg_logger, &arg_capsule, &arg_width, &arg_height,  &arg_capsule_out, &arg_width_out, &arg_height_out, &arg_use_super_sampling))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule);
  DeviceVector* out = device_vector_from_capsule(arg_capsule_out);

  if (img == nullptr || out == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  float* img_data = img->ptr<float>();
  float* out_data = out->ptr<float>();

  cuda::rescale_float32(img_data, arg_width, arg_height, out_data, arg_width_out, arg_height_out, arg_use_super_sampling);

  Py_INCREF(Py_None);
  return Py_None;
}