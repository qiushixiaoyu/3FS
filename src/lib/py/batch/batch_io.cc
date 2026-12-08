#include "hf3fs_batch.h"

namespace py = pybind11;
using hf3fs::python_batch::Batch;
using hf3fs::python_batch::Buffers;

#ifdef HF3FS_TEST_API
extern "C" int hf3fs_test_live_objects();
PYBIND11_MODULE(hf3fs_py_batch_test, m) {
  m.def("live_objects", &hf3fs_test_live_objects);
#else
PYBIND11_MODULE(hf3fs_py_batch, m) {
#endif
  py::class_<Buffers>(m, "Buffers").def(py::init<const py::list &>());
  py::class_<Batch>(m, "Batch")
      .def(py::init<const std::string &, size_t, size_t, int, bool, size_t, bool>(),
           py::arg("path"), py::arg("size"), py::arg("page_size"), py::arg("entries"),
           py::arg("read"), py::arg("payload_size") = 0, py::arg("existing_only") = false)
      .def("io", &Batch::io, py::arg("offsets"), py::arg("buffers"))
      .def("read_pairs", &Batch::read_pairs, py::arg("offsets"), py::arg("first"), py::arg("second"),
           py::arg("stride"), "Read two fields per slot and return the length of the completed prefix in slots.")
      .def("flush", &Batch::flush)
      .def("close", &Batch::close);
}
