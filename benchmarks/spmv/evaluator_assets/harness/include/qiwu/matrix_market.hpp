#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace kernelperf {

template <typename Scalar>
struct CsrMatrix {
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t declared_nnz = 0;
    std::vector<int32_t> row_offsets;
    std::vector<int32_t> column_indices;
    std::vector<Scalar> values;
    bool complex_projected_to_real = false;
};

inline std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

// SplitMix64 with an exact conversion to weights in [0.5, 1.5).
// Derive one weight per stored coordinate before expanding its mirror.
inline float pattern_weight(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t bits = state;
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    bits ^= bits >> 31;
    return 0.5f + static_cast<float>(bits >> 41) * 0x1p-23f;
}

template <typename Scalar>
CsrMatrix<Scalar> load_matrix_market(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open matrix: " + path);
    }

    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("empty Matrix Market file: " + path);
    }
    std::istringstream header_stream(line);
    std::string banner;
    std::string object;
    std::string format;
    std::string field;
    std::string symmetry;
    header_stream >> banner >> object >> format >> field >> symmetry;
    object = lowercase(object);
    format = lowercase(format);
    field = lowercase(field);
    symmetry = lowercase(symmetry);
    if (banner != "%%MatrixMarket" || object != "matrix" || format != "coordinate") {
        throw std::runtime_error("only Matrix Market coordinate matrices are supported");
    }
    if (field != "real" && field != "integer" && field != "pattern" && field != "complex") {
        throw std::runtime_error("unsupported Matrix Market field: " + field);
    }
    const bool mirrored =
        symmetry == "symmetric" || symmetry == "hermitian" || symmetry == "skew-symmetric";
    const bool skew = symmetry == "skew-symmetric";
    if (!mirrored && symmetry != "general") {
        throw std::runtime_error("unsupported Matrix Market symmetry: " + symmetry);
    }
    if (mirrored && object == "matrix" && format == "coordinate") {
        // Matrix Market stores symmetric matrices as square matrices. Rejecting
        // malformed rectangular input avoids writing transposed rows out of range.
    }

    do {
        if (!std::getline(input, line)) {
            throw std::runtime_error("missing Matrix Market dimensions");
        }
    } while (line.empty() || line[0] == '%');

    CsrMatrix<Scalar> matrix;
    matrix.complex_projected_to_real = field == "complex";
    std::istringstream dimensions(line);
    dimensions >> matrix.rows >> matrix.cols >> matrix.declared_nnz;
    if (
        !dimensions || matrix.rows <= 0 || matrix.cols <= 0 || matrix.declared_nnz <= 0 ||
        matrix.rows > std::numeric_limits<int32_t>::max() ||
        matrix.cols > std::numeric_limits<int32_t>::max()
    ) {
        throw std::runtime_error("invalid or unsupported Matrix Market dimensions");
    }

    using Entry = std::tuple<int32_t, int32_t, Scalar>;
    std::vector<Entry> entries;
    entries.reserve(static_cast<size_t>(matrix.declared_nnz) * (mirrored ? 2U : 1U));
    uint64_t weight_state = 0x243f6a8885a308d3ULL
        ^ (static_cast<uint64_t>(matrix.rows) << 32) ^ static_cast<uint64_t>(matrix.cols)
        ^ static_cast<uint64_t>(matrix.declared_nnz);
    int64_t loaded = 0;
    while (loaded < matrix.declared_nnz && std::getline(input, line)) {
        if (line.empty() || line[0] == '%') {
            continue;
        }
        std::istringstream row_stream(line);
        int64_t row = 0;
        int64_t col = 0;
        double value = 0.0;
        row_stream >> row >> col;
        if (!row_stream) {
            throw std::runtime_error("invalid Matrix Market entry");
        }
        if (field == "pattern") {
            value = pattern_weight(weight_state);
        } else {
            row_stream >> value;
            if (!row_stream) {
                throw std::runtime_error("invalid Matrix Market entry value");
            }
            if (field == "complex") {
                double imaginary_value = 0.0;
                row_stream >> imaginary_value;
                if (!row_stream) {
                    throw std::runtime_error("invalid Matrix Market complex entry value");
                }
            }
        }
        --row;
        --col;
        if (row < 0 || row >= matrix.rows || col < 0 || col >= matrix.cols) {
            throw std::runtime_error("Matrix Market index out of bounds");
        }
        if (mirrored && matrix.rows != matrix.cols) {
            throw std::runtime_error("symmetric Matrix Market input must be square");
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error("Matrix Market contains a non-finite value");
        }
        const auto typed_value = static_cast<Scalar>(value);
        entries.emplace_back(
            static_cast<int32_t>(row),
            static_cast<int32_t>(col),
            typed_value
        );
        if (mirrored && row != col) {
            entries.emplace_back(
                static_cast<int32_t>(col),
                static_cast<int32_t>(row),
                skew ? -typed_value : typed_value
            );
        }
        ++loaded;
    }
    if (loaded != matrix.declared_nnz) {
        throw std::runtime_error("Matrix Market file ended before all entries were read");
    }
    if (entries.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("expanded matrix nnz exceeds signed int32 CSR capacity");
    }

    std::sort(entries.begin(), entries.end(), [](const Entry& left, const Entry& right) {
        return std::tie(std::get<0>(left), std::get<1>(left))
            < std::tie(std::get<0>(right), std::get<1>(right));
    });

    matrix.row_offsets.assign(static_cast<size_t>(matrix.rows) + 1, 0);
    matrix.column_indices.resize(entries.size());
    matrix.values.resize(entries.size());
    for (const auto& entry : entries) {
        ++matrix.row_offsets[static_cast<size_t>(std::get<0>(entry)) + 1];
    }
    for (int64_t row = 0; row < matrix.rows; ++row) {
        matrix.row_offsets[static_cast<size_t>(row) + 1] +=
            matrix.row_offsets[static_cast<size_t>(row)];
    }
    std::vector<int32_t> cursor = matrix.row_offsets;
    for (const auto& entry : entries) {
        const int32_t row = std::get<0>(entry);
        const int32_t position = cursor[static_cast<size_t>(row)]++;
        matrix.column_indices[static_cast<size_t>(position)] = std::get<1>(entry);
        matrix.values[static_cast<size_t>(position)] = std::get<2>(entry);
    }
    return matrix;
}

}  // namespace kernelperf
