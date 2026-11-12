#include "include/definitions.h"

#define NO_IMPORT_ARRAY

void device_vector_capsule_destructor(PyObject* capsule)
{
  void* ptr = PyCapsule_GetPointer(capsule, nullptr);

  DeviceVector* vec = reinterpret_cast<DeviceVector*>(ptr);

  delete vec;
}

PyObject* device_vector_capsule(size_t n_bytes)
{
  DeviceVector* vec = new DeviceVector(n_bytes);

  PyObject* capsule = PyCapsule_New(vec, nullptr, device_vector_capsule_destructor);

  return capsule;
}

DeviceVector* device_vector_from_capsule(PyObject* capsule)
{
  return reinterpret_cast<DeviceVector*>(PyCapsule_GetPointer(capsule, nullptr));
}

char const* device_vector_docstr = 
"Allocate a GPU vector\n"
"\n"
"Arguments:\n"
"  logger --\n"
"  n      -- byte count\n";

PyObject*
device_vector(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  size_t arg_n_bytes;

  if (!PyArg_ParseTuple(args, "On", &arg_logger, &arg_n_bytes))
  {
      return NULL;
  }

  PyObject* capsule = device_vector_capsule(arg_n_bytes);

  return capsule;
}
