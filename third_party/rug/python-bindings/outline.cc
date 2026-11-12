#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include "../cuda/include/definitions.h"
#include <npp.h>

PyObject*
outline(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule;
  PyObject *arg_capsule_outline;
  PyObject *arg_capsule_outline_small;
  size_t arg_width_small;
  size_t arg_height_small;
  size_t arg_width;
  size_t arg_height;

  if (!PyArg_ParseTuple(args, "OOnnOnnO", &arg_logger, &arg_capsule, &arg_width, &arg_height, &arg_capsule_outline,
                                          &arg_width_small, &arg_height_small, &arg_capsule_outline_small))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule);
  DeviceVector* outline = device_vector_from_capsule(arg_capsule_outline);
  DeviceVector* outline_small = device_vector_from_capsule(arg_capsule_outline_small);

  if (img == nullptr || outline == nullptr || outline_small == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  uint8_t* img_data = img->ptr<uint8_t>();
  float* outline_data = outline->ptr<float>();
  float* outline_small_data = outline_small->ptr<float>();
  
  cuda::outline(img_data, arg_width, arg_height, outline_data, arg_width_small, arg_height_small, outline_small_data);

  Py_INCREF(Py_None);
  return Py_None;
}