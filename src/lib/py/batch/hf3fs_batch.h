// Owned CPU buffers -> one native prepare/submit/reap/copy call per batch.
// No Python userdata is accessed while the GIL is released.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <hf3fs_usrbio.h>
#include <limits>
#include <mutex>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
namespace hf3fs::python_batch {
namespace py = pybind11;
static void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

// Buffer exports keep their exporters and backing Tensor/ndarray storage alive.
// The caller retains exclusive access to these pages until io() returns.
class Buffers {
 public:
  std::vector<py::buffer_info> views;
  explicit Buffers(const py::list &objects) {
    for (auto obj : objects) {
      auto b = py::cast<py::buffer>(obj).request();
      ssize_t stride = b.itemsize;
      for (ssize_t dim = b.ndim; dim-- > 0;) {
        require(b.shape[dim] >= 0 && (b.shape[dim] <= 1 || b.strides[dim] == stride), "non-contiguous CPU buffer");
        stride *= b.shape[dim];
      }
      require(b.size > 0 && b.itemsize > 0, "empty CPU buffer");
      views.push_back(std::move(b));
    }
  }
};

class Batch {
  hf3fs_iov iov{};
  hf3fs_ior ior{};
  int fd = -1, depth;
  size_t bs, file_size, payload_size, pending = 0;
  bool read_mode, have_iov = false, have_ior = false, registered = false, closed = false;
  std::mutex mutex;

  void release_resources() {
    // Never release memory/FD while a prepared operation can still touch it.
    require(pending == 0, "outstanding I/O: resources retained");
    if (have_ior) {
      hf3fs_iordestroy(&ior);
      have_ior = false;
    }
    if (have_iov) {
      hf3fs_iovdestroy(&iov);
      have_iov = false;
    }
    if (registered) {
      hf3fs_dereg_fd(fd);
      registered = false;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    closed = true;
  }

 public:
  Batch(const std::string &path, size_t size, size_t page_size, int entries, bool read, size_t payload = 0, bool existing_only = false)
      : depth(entries),
        bs(page_size),
        file_size(size),
        payload_size(payload),
        read_mode(read) {
    require(depth > 0 && depth <= 4096 && bs > 0 && bs <= SIZE_MAX / depth, "invalid ring dimensions");
    require(size > 0 && size <= size_t(std::numeric_limits<off_t>::max()), "invalid file size");
    require(!payload_size || (payload_size <= bs && bs % 4096 == 0 && bs - payload_size < 4096),
            "padded page must be a payload rounded up to 4096 bytes");
    try {
      const int flags = existing_only ? (read ? O_RDONLY : O_RDWR) : (O_RDWR | O_CREAT);
      fd = ::open(path.c_str(), flags | O_CLOEXEC, 0600);
      require(fd >= 0, "open failed");
      struct stat st{};
      require(::fstat(fd, &st) == 0, "fstat failed");
      // Do not silently truncate an existing file belonging to another layout.
      require((!existing_only && st.st_size == 0) || size_t(st.st_size) == size, "existing file size mismatch");
      if (st.st_size == 0) require(::ftruncate(fd, size) == 0, "ftruncate failed");
      char mount[256]{};
      int n = hf3fs_extract_mount_point(mount, sizeof(mount), path.c_str());
      require(n > 0 && size_t(n) <= sizeof(mount), "not a 3FS path");
      require(hf3fs_reg_fd(fd, 0) <= 0, "register FD failed");
      registered = true;
      require(hf3fs_iovcreate(&iov, mount, bs * depth, 0, -1) == 0, "iovcreate failed");
      have_iov = true;
      require(hf3fs_iorcreate4(&ior, mount, depth, read, 0, 1, -1, 0) == 0, "iorcreate failed");
      have_ior = true;
    } catch (...) {
      release_resources();
      throw;
    }
  }

  std::vector<int64_t> io(const std::vector<size_t> &offsets, Buffers &buffers) {
    require(offsets.size() == buffers.views.size() && offsets.size() <= size_t(depth), "invalid batch size");
    // Validate the WHOLE batch before preparing the first operation.
    std::vector<size_t> sizes;
    for (size_t i = 0; i < offsets.size(); ++i) {
      const auto &v = buffers.views[i];
      size_t bytes = size_t(v.size) * size_t(v.itemsize);
      require(bytes <= bs && offsets[i] <= file_size && bytes <= file_size - offsets[i],
              "page outside file/buffer bounds");
      require(!read_mode || !v.readonly, "read destination is read-only");
      require(!payload_size || (bytes == payload_size && offsets[i] % 4096 == 0 &&
                                bs <= file_size - offsets[i]), "invalid padded full page");
      sizes.push_back(bytes);
    }
    auto encode = [&](size_t i, uint8_t *dest) {
      std::memcpy(dest, buffers.views[i].ptr, sizes[i]);
      if (payload_size) std::memset(dest + payload_size, 0, bs - payload_size);
    };
    auto decode = [&](size_t i, const uint8_t *src) -> int64_t {
      std::memcpy(buffers.views[i].ptr, src, sizes[i]);
      return payload_size ? bs : sizes[i];
    };
    auto lengths = sizes;
    if (payload_size) std::fill(lengths.begin(), lengths.end(), bs);
    auto results = transfer(offsets, lengths, encode, decode);
    if (payload_size)
      for (size_t i = 0; i < results.size(); ++i) {
        if (results[i] < 0) continue;
        if (results[i] != int64_t(bs)) results[i] = -EIO;
        else results[i] = payload_size;
      }
    return results;
  }

  // Each disk slot contains two fixed-size fields followed by optional padding.
  // Return the number of slots before the first incomplete extent. Later complete
  // extents in the same batch may already have populated their destinations.
  size_t read_pairs(const std::vector<size_t> &offsets, Buffers &first, Buffers &second, size_t stride) {
    require(read_mode, "read_pairs requires a read ring");
    require(stride && stride % 4096 == 0 && stride <= bs && bs % 4096 == 0, "invalid paired read geometry");
    require(offsets.size() == first.views.size() && offsets.size() == second.views.size(),
            "mismatched paired read destinations");
    if (offsets.empty()) return 0;

    auto bytes = [](const py::buffer_info &view) { return size_t(view.size) * size_t(view.itemsize); };
    const size_t first_bytes = bytes(first.views.front());
    const size_t second_bytes = bytes(second.views.front());
    require(first_bytes <= stride && second_bytes <= stride - first_bytes, "paired fields exceed slot size");
    for (size_t i = 0; i < offsets.size(); ++i) {
      require(!first.views[i].readonly && !second.views[i].readonly &&
                  bytes(first.views[i]) == first_bytes && bytes(second.views[i]) == second_bytes,
              "invalid paired read destination");
      require(offsets[i] % 4096 == 0 && offsets[i] <= file_size && stride <= file_size - offsets[i],
              "paired read offset unaligned or outside file");
    }

    const size_t slots_per_entry = bs / stride;
    size_t next = 0;
    while (next < offsets.size()) {
      std::vector<size_t> starts, positions, lengths;
      while (next < offsets.size() && starts.size() < size_t(depth)) {
        const size_t start = next++;
        while (next < offsets.size() && next - start < slots_per_entry &&
               offsets[next] == offsets[next - 1] + stride) {
          ++next;
        }
        starts.push_back(start);
        positions.push_back(offsets[start]);
        lengths.push_back((next - start) * stride);
      }
      auto scatter = [&](size_t entry, const uint8_t *src) -> int64_t {
        const size_t begin = starts[entry];
        const size_t end = begin + lengths[entry] / stride;
        for (size_t slot = begin; slot < end; ++slot, src += stride) {
          std::memcpy(first.views[slot].ptr, src, first_bytes);
          std::memcpy(second.views[slot].ptr, src + first_bytes, second_bytes);
        }
        return lengths[entry];
      };
      auto results = transfer(positions, lengths, [](size_t, uint8_t *) {}, scatter);
      for (size_t entry = 0; entry < results.size(); ++entry) {
        if (results[entry] != int64_t(lengths[entry])) return starts[entry];
      }
    }
    return offsets.size();
  }

  // Callbacks run with the GIL released. Decode only complete reads and keep each
  // entry's completion tied to its offset even if the CQEs arrive out of order.
  template <typename Encode, typename Decode>
  std::vector<int64_t> transfer(const std::vector<size_t>& offsets, const std::vector<size_t>& lengths,
                                 Encode encode, Decode decode) {
    require(offsets.size() == lengths.size() && offsets.size() <= size_t(depth), "invalid batch size");
    for (size_t i = 0; i < lengths.size(); ++i)
      require(lengths[i] > 0 && lengths[i] <= bs && offsets[i] <= file_size &&
              lengths[i] <= file_size - offsets[i], "I/O outside file or staging buffer");
    std::vector<int64_t> results(offsets.size(), 0);
    std::vector<hf3fs_cqe> cqes(offsets.size());
    std::vector<bool> seen(offsets.size(), false);
    py::gil_scoped_release no_gil;
    std::lock_guard<std::mutex> hold(mutex);
    require(!closed && pending == 0, "closed or undrained client");
    if (offsets.empty()) return results;
    if (!read_mode)
      for (size_t i = 0; i < offsets.size(); ++i) encode(i, iov.base + i * bs);
    bool prep_error = false, completion_error = false;
    for (size_t i = 0; i < offsets.size(); ++i) {
      int r = hf3fs_prep_io(&ior,
                            &iov,
                            read_mode,
                            iov.base + i * bs,
                            fd,
                            offsets[i],
                            lengths[i],
                            reinterpret_cast<void *>(i + 1));
      if (r < 0) {
        prep_error = true;
        break;
      }
      ++pending;
    }
    // Prepare can become visible before submit. Drain even on partial prepare.
    bool submit_error = pending && hf3fs_submit_ios(&ior) != 0;
    while (pending) {
      int got = hf3fs_wait_for_ios(&ior, cqes.data(), pending, pending, nullptr);
      if (got == -EINTR || got == -EAGAIN || got == 0) continue;
      // An invalid ring cannot be safely reclaimed. close()/destruction retain
      // registered resources in this exceptional case until process teardown.
      require(got > 0 && size_t(got) <= pending, "unrecoverable wait: outstanding resources retained");
      pending -= got;
      for (int j = 0; j < got; ++j) {
        size_t i = reinterpret_cast<uintptr_t>(cqes[j].userdata) - 1;
        if (i >= offsets.size() || seen[i]) {
          completion_error = true;
          continue;
        }
        seen[i] = true;
        auto result = cqes[j].result;
        results[i] = result > int64_t(lengths[i]) ? -EIO : result;
      }
    }
    require(!prep_error && !submit_error && !completion_error, "batch submission/completion error (drained)");
    if (read_mode)
      for (size_t i = 0; i < offsets.size(); ++i)
        if (results[i] == int64_t(lengths[i])) results[i] = decode(i, iov.base + i * bs);
    return results;
  }

  void flush() {
    py::gil_scoped_release no_gil;
    std::lock_guard<std::mutex> hold(mutex);
    require(!closed && pending == 0, "closed or undrained client");
    require(::fsync(fd) == 0, "fsync failed");
  }

  void close() {
    py::gil_scoped_release no_gil;
    std::lock_guard<std::mutex> hold(mutex);
    release_resources();
  }
  ~Batch() {
    // Python holds self for every active method call; destruction has no racers.
    if (!pending) release_resources();
  }
};

}  // namespace hf3fs::python_batch
