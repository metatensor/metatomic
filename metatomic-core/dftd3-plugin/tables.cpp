#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include <metatomic.hpp>

#include "./tables.hpp"

using namespace dftd3;

static const unsigned char RCOV_NPY[] = {
#include "rcov.npy.inc"
};

static const unsigned char R4R2_NPY[] = {
#include "r4r2.npy.inc"
};

static const unsigned char CN_REF_NPY[] = {
#include "cn_ref.npy.inc"
};

static const unsigned char C6_NPY[] = {
#include "c6.npy.inc"
};

namespace {

/// A C-ordered f32 array read from an embedded `.npy` file
struct NpyArray {
    std::vector<size_t> shape;
    std::vector<float> data;
};

NpyArray read_npy(const unsigned char* bytes, size_t size, const std::string& name) {
    auto error = [&](const std::string& message) {
        return metatomic::Error("invalid embedded DFT-D3 tables (" + name + "): " + message);
    };

    if (size < 10 || std::memcmp(bytes, "\x93NUMPY", 6) != 0) {
        throw error("not an npy file");
    }

    size_t header_start = 0;
    size_t header_length = 0;
    if (bytes[6] == 1) {
        header_start = 10;
        header_length = static_cast<size_t>(bytes[8]) | (static_cast<size_t>(bytes[9]) << 8);
    } else {
        header_start = 12;
        header_length = static_cast<size_t>(bytes[8]) | (static_cast<size_t>(bytes[9]) << 8)
            | (static_cast<size_t>(bytes[10]) << 16) | (static_cast<size_t>(bytes[11]) << 24);
    }
    if (header_start + header_length > size) {
        throw error("truncated header");
    }

    auto header = std::string(reinterpret_cast<const char*>(bytes + header_start), header_length);
    if (header.find("'descr': '<f4'") == std::string::npos || header.find("'fortran_order': False") == std::string::npos) {
        throw error("expected a C-ordered little-endian f32 array, got " + header);
    }

    const auto shape_key = std::string("'shape': (");
    auto shape_start = header.find(shape_key);
    if (shape_start == std::string::npos) {
        throw error("missing shape");
    }
    shape_start += shape_key.size();
    auto shape_end = header.find(')', shape_start);
    if (shape_end == std::string::npos) {
        throw error("invalid shape");
    }

    auto array = NpyArray();
    auto dimensions = header.substr(shape_start, shape_end - shape_start);
    size_t position = 0;
    while (position < dimensions.size()) {
        auto comma = dimensions.find(',', position);
        if (comma == std::string::npos) {
            comma = dimensions.size();
        }
        auto dimension = dimensions.substr(position, comma - position);
        dimension.erase(std::remove(dimension.begin(), dimension.end(), ' '), dimension.end());
        if (!dimension.empty()) {
            array.shape.push_back(static_cast<size_t>(std::stoul(dimension)));
        }
        position = comma + 1;
    }

    size_t count = 1;
    for (auto dimension: array.shape) {
        count *= dimension;
    }

    const auto* data = bytes + header_start + header_length;
    if (size - header_start - header_length != 4 * count) {
        throw error("data size does not match the shape");
    }

    array.data.resize(count);
    for (size_t i = 0; i < count; i++) {
        // decode little-endian bytes independently of the host byte order
        auto bits = static_cast<uint32_t>(data[4 * i])
            | (static_cast<uint32_t>(data[4 * i + 1]) << 8)
            | (static_cast<uint32_t>(data[4 * i + 2]) << 16)
            | (static_cast<uint32_t>(data[4 * i + 3]) << 24);
        std::memcpy(&array.data[i], &bits, sizeof(float));
    }

    return array;
}

/// The full tables, indexed by atomic number
struct EmbeddedTables {
    NpyArray rcov;
    NpyArray r4r2;
    NpyArray cn_ref;
    NpyArray c6;
};

const EmbeddedTables& embedded_tables() {
    static const auto TABLES = EmbeddedTables{
        read_npy(RCOV_NPY, sizeof(RCOV_NPY), "rcov.npy"),
        read_npy(R4R2_NPY, sizeof(R4R2_NPY), "r4r2.npy"),
        read_npy(CN_REF_NPY, sizeof(CN_REF_NPY), "cn_ref.npy"),
        read_npy(C6_NPY, sizeof(C6_NPY), "c6.npy"),
    };
    return TABLES;
}

} // namespace

ElementTables::ElementTables(std::vector<int32_t> atomic_numbers) {
    const auto& tables = embedded_tables();
    if (tables.cn_ref.shape.size() != 2) {
        throw metatomic::Error("invalid embedded DFT-D3 tables: cn_ref must be a 2D array");
    }
    // n_z is the largest atomic number + 1, index 0 is unused
    auto n_z = tables.cn_ref.shape[0];
    auto m = tables.cn_ref.shape[1];
    if (m > MP || tables.rcov.shape != std::vector<size_t>{n_z} || tables.r4r2.shape != std::vector<size_t>{n_z}
        || tables.c6.shape != std::vector<size_t>{n_z, n_z, m, m}) {
        throw metatomic::Error("invalid embedded DFT-D3 tables: inconsistent shapes");
    }

    std::sort(atomic_numbers.begin(), atomic_numbers.end());
    atomic_numbers.erase(std::unique(atomic_numbers.begin(), atomic_numbers.end()), atomic_numbers.end());
    for (auto z: atomic_numbers) {
        if (z < 1 || static_cast<size_t>(z) >= n_z) {
            throw metatomic::Error(
                "DFT-D3 needs atomic numbers as atomic types, and has parameters for 1 to "
                + std::to_string(n_z - 1) + ", got " + std::to_string(z)
            );
        }
    }

    this->n_elements = atomic_numbers.size();
    auto max_z = atomic_numbers.empty() ? 0 : static_cast<size_t>(atomic_numbers.back());
    this->lookup = std::vector<int32_t>(max_z + 1, -1);
    this->cn_ref = std::vector<double>(n_elements * MP, -1.0);
    this->c6 = std::vector<double>(n_elements * n_elements * MP * MP, 0.0);

    for (size_t e = 0; e < n_elements; e++) {
        auto z = static_cast<size_t>(atomic_numbers[e]);
        this->lookup[z] = static_cast<int32_t>(e);
        this->rcov.push_back(static_cast<double>(tables.rcov.data[z]));
        this->r4r2.push_back(static_cast<double>(tables.r4r2.data[z]));
        for (size_t slot = 0; slot < m; slot++) {
            this->cn_ref[e * MP + slot] = static_cast<double>(tables.cn_ref.data[z * m + slot]);
        }

        for (size_t f = 0; f < n_elements; f++) {
            auto z2 = static_cast<size_t>(atomic_numbers[f]);
            for (size_t a = 0; a < m; a++) {
                for (size_t b = 0; b < m; b++) {
                    auto value = tables.c6.data[((z * n_z + z2) * m + a) * m + b];
                    this->c6[((e * n_elements + f) * MP + a) * MP + b] = static_cast<double>(value);
                }
            }
        }
    }
}

std::vector<double> dftd3::covalent_radii() {
    const auto& rcov = embedded_tables().rcov;
    return std::vector<double>(rcov.data.begin(), rcov.data.end());
}
