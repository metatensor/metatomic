#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace dftd3 {

/// Memory on a CUDA device, holding a copy of some host data. The memory is
/// freed with this array.
class DeviceArray {
public:
    /// Copy `bytes` bytes from `host` to a new allocation on `device`
    DeviceArray(int32_t device, const void* host, size_t bytes);
    ~DeviceArray();

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    DeviceArray(DeviceArray&&) = delete;
    DeviceArray& operator=(DeviceArray&&) = delete;

    const void* data() const {
        return data_;
    }

private:
    int32_t device_;
    void* data_ = nullptr;
};

/// The tables of one set of elements on one CUDA device, in the floating point
/// type DFT-D3 computes in (see `ElementTables` for the layout)
struct DeviceTables {
    size_t n_elements;
    std::unique_ptr<DeviceArray> lookup;
    std::unique_ptr<DeviceArray> r4r2;
    std::unique_ptr<DeviceArray> cn_ref;
    std::unique_ptr<DeviceArray> c6;
};

} // namespace dftd3
