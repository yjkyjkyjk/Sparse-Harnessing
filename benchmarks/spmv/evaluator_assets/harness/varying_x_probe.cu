// Separate varying-x correctness probe; NEVER a performance benchmark.
#include <qiwu/gpu_runtime.h>
#if !defined(QIWU_BACKEND_HIP)
#include <cusparse.h>
#endif
#include <qiwu/spmv_plugin.cuh>
#include <qiwu/matrix_market.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace kernelperf {

using SpmvCsrMatrix = CsrMatrix<QiwuSpmvScalar>;

int environment_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        return fallback;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (!end || *end != '\0' || parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
        throw std::runtime_error(std::string("invalid environment value: ") + name);
    }
    return static_cast<int>(parsed);
}

int64_t environment_int64(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        throw std::runtime_error(std::string(name) + " is required");
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (!end || *end != '\0' || parsed <= 0) {
        throw std::runtime_error(std::string("invalid environment value: ") + name);
    }
    return static_cast<int64_t>(parsed);
}

double environment_double(const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        return fallback;
    }
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (!end || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.0) {
        throw std::runtime_error(std::string("invalid environment value: ") + name);
    }
    return parsed;
}

struct StandardSpmvResult {
    std::vector<long double> values;
    std::vector<long double> scales;
};

StandardSpmvResult standard_spmv(
    const SpmvCsrMatrix& matrix,
    const std::vector<QiwuSpmvScalar>& x
) {
    StandardSpmvResult result{
        std::vector<long double>(static_cast<size_t>(matrix.rows), 0.0L),
        std::vector<long double>(static_cast<size_t>(matrix.rows), 0.0L),
    };
    for (int64_t row = 0; row < matrix.rows; ++row) {
        const int32_t begin = matrix.row_offsets[static_cast<size_t>(row)];
        const int32_t end = matrix.row_offsets[static_cast<size_t>(row) + 1];
        for (int32_t index = begin; index < end; ++index) {
            const long double product =
                static_cast<long double>(matrix.values[static_cast<size_t>(index)]) *
                static_cast<long double>(x[static_cast<size_t>(
                    matrix.column_indices[static_cast<size_t>(index)]
                )]);
            result.values[static_cast<size_t>(row)] += product;
            result.scales[static_cast<size_t>(row)] += std::abs(product);
        }
    }
    return result;
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        qiwu_spmv_check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&data_), count_ * sizeof(T)),
            "cudaMalloc platform buffer"
        );
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (data_) {
            cudaFree(data_);
        }
    }

    T* get() const { return data_; }
    T* release() {
        T* value = data_;
        data_ = nullptr;
        return value;
    }
    size_t bytes() const { return count_ * sizeof(T); }

private:
    T* data_ = nullptr;
    size_t count_ = 0;
};

class Stream {
public:
    Stream() {
        qiwu_spmv_check_cuda(
            cudaStreamCreateWithFlags(&value_, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags"
        );
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() {
        if (value_) {
            cudaStreamDestroy(value_);
        }
    }
    operator cudaStream_t() const { return value_; }

private:
    cudaStream_t value_ = nullptr;
};

class Event {
public:
    Event() { qiwu_spmv_check_cuda(cudaEventCreate(&value_), "cudaEventCreate"); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() {
        if (value_) {
            cudaEventDestroy(value_);
        }
    }
    operator cudaEvent_t() const { return value_; }

private:
    cudaEvent_t value_ = nullptr;
};

class CandidateStorageGuard {
public:
    CandidateStorageGuard(
        QiwuSpmvStorage*& storage,
        cudaStream_t stream,
        std::string& destroy_error
    ) : storage_(storage), stream_(stream), destroy_error_(destroy_error) {}

    CandidateStorageGuard(const CandidateStorageGuard&) = delete;
    CandidateStorageGuard& operator=(const CandidateStorageGuard&) = delete;

    ~CandidateStorageGuard() noexcept {
        if (!storage_) {
            return;
        }
        QiwuSpmvStorage* failed_storage = storage_;
        storage_ = nullptr;
        try {
            qiwu_spmv_destroy(failed_storage, stream_);
        } catch (const std::exception& error) {
            destroy_error_ = error.what();
            cudaDeviceSynchronize();
        } catch (...) {
            destroy_error_ = "unknown exception";
            cudaDeviceSynchronize();
        }
    }

private:
    QiwuSpmvStorage*& storage_;
    cudaStream_t stream_;
    std::string& destroy_error_;
};

std::string json_escape(const std::string& value) {
    std::ostringstream output;
    for (const unsigned char character : value) {
        switch (character) {
            case '\\': output << "\\\\"; break;
            case '"': output << "\\\""; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (character < 0x20) {
                    output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                           << static_cast<int>(character) << std::dec;
                } else {
                    output << character;
                }
        }
    }
    return output.str();
}

void emit_failure(
    const std::string& stage,
    const std::string& error,
    const std::string& destroy_error
) {
    std::cout << "{\"status\":\"error\",\"stage\":\"" << json_escape(stage)
              << "\",\"error\":\"" << json_escape(error) << "\"";
    if (!destroy_error.empty()) {
        std::cout << ",\"destroy_error\":\"" << json_escape(destroy_error) << "\"";
    }
    std::cout << "}" << std::endl;
}

const char* data_type_name() {
#if defined(QIWU_SPMV_FP64)
    return "fp64";
#else
    return "fp32";
#endif
}

const char* reference_precision_name() {
    return "long double";
}

void write_json_number(std::ostream& output, long double value) {
    const double narrowed = static_cast<double>(value);
    if (std::isfinite(narrowed)) {
        output << narrowed;
    } else {
        output << "null";
    }
}

long double output_ulp(long double reference) {
    const QiwuSpmvScalar stored = static_cast<QiwuSpmvScalar>(reference);
    QiwuSpmvScalar next = std::nextafter(
        stored,
        std::numeric_limits<QiwuSpmvScalar>::infinity()
    );
    if (!std::isfinite(static_cast<long double>(next))) {
        next = std::nextafter(
            stored,
            -std::numeric_limits<QiwuSpmvScalar>::infinity()
        );
    }
    const long double spacing = std::abs(
        static_cast<long double>(next) - static_cast<long double>(stored)
    );
    return std::max(
        spacing,
        static_cast<long double>(std::numeric_limits<QiwuSpmvScalar>::denorm_min())
    );
}

}  // namespace kernelperf

int main() {
    using namespace kernelperf;

    QiwuSpmvStorage* storage = nullptr;
    std::string stage = "setup";
    std::string destroy_error;
    try {
        const char* matrix_path = std::getenv("KERNELPERF_MATRIX_PATH");
        if (!matrix_path || !*matrix_path) {
            throw std::runtime_error("KERNELPERF_MATRIX_PATH is required");
        }
        const int warmup = environment_int("KERNELPERF_WARMUP", 5);
        const int iterations = environment_int("KERNELPERF_ITERATIONS", 20);
        const int64_t expected_rows = environment_int64("KERNELPERF_MATRIX_ROWS");
        const int64_t expected_cols = environment_int64("KERNELPERF_MATRIX_COLS");
        const double validation_safety_factor = environment_double(
            "KERNELPERF_VALIDATION_SAFETY_FACTOR", 4.0
        );

        const auto matrix = load_matrix_market<QiwuSpmvScalar>(matrix_path);
        if (matrix.rows != expected_rows || matrix.cols != expected_cols) {
            std::ostringstream message;
            message << "dataset metadata mismatch: expected " << expected_rows << "x"
                    << expected_cols << ", loaded " << matrix.rows << "x" << matrix.cols;
            throw std::runtime_error(message.str());
        }

        std::vector<QiwuSpmvScalar> host_x(static_cast<size_t>(matrix.cols));
        for (int64_t col = 0; col < matrix.cols; ++col) {
            const int value = static_cast<int>(
                (static_cast<uint64_t>(col) * 17U + 13U) % 31U
            ) - 15;
            host_x[static_cast<size_t>(col)] =
                static_cast<QiwuSpmvScalar>(value) /
                static_cast<QiwuSpmvScalar>(7);
        }
        StandardSpmvResult expected = standard_spmv(matrix, host_x);
        const std::vector<QiwuSpmvScalar> sentinel(
            static_cast<size_t>(matrix.rows),
            std::numeric_limits<QiwuSpmvScalar>::quiet_NaN()
        );

        Stream stream;
        DeviceBuffer<int32_t> device_row_offsets(matrix.row_offsets.size());
        DeviceBuffer<int32_t> device_column_indices(matrix.column_indices.size());
        DeviceBuffer<QiwuSpmvScalar> device_values(matrix.values.size());
        DeviceBuffer<QiwuSpmvScalar> device_x(host_x.size());
        DeviceBuffer<QiwuSpmvScalar> device_y(sentinel.size());
        qiwu_spmv_check_cuda(
            cudaMemcpyAsync(
                device_row_offsets.get(),
                matrix.row_offsets.data(),
                device_row_offsets.bytes(),
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy CSR row offsets"
        );
        qiwu_spmv_check_cuda(
            cudaMemcpyAsync(
                device_column_indices.get(),
                matrix.column_indices.data(),
                device_column_indices.bytes(),
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy CSR column indices"
        );
        qiwu_spmv_check_cuda(
            cudaMemcpyAsync(
                device_values.get(),
                matrix.values.data(),
                device_values.bytes(),
                cudaMemcpyHostToDevice,
                stream
            ),
            "copy CSR values"
        );
        qiwu_spmv_check_cuda(
            cudaMemcpyAsync(
                device_x.get(), host_x.data(), device_x.bytes(), cudaMemcpyHostToDevice, stream
            ),
            "copy x"
        );
        qiwu_spmv_check_cuda(
            cudaMemcpyAsync(
                device_y.get(), sentinel.data(), device_y.bytes(), cudaMemcpyHostToDevice, stream
            ),
            "initialize y"
        );
        qiwu_spmv_check_cuda(
            cudaStreamSynchronize(stream),
            "synchronize platform input setup"
        );

        const QiwuSpmvCsrInput input{
            QIWU_SPMV_DATA_TYPE,
            matrix.rows,
            matrix.cols,
            static_cast<int64_t>(matrix.values.size()),
            matrix.row_offsets.data(),
            matrix.column_indices.data(),
            matrix.values.data(),
            device_row_offsets.get(),
            device_column_indices.get(),
            device_values.get(),
        };
        QiwuSpmvExecutionContext context{
            device_x.get(),
            device_y.get(),
        };
        CandidateStorageGuard storage_guard(storage, stream, destroy_error);

        stage = "preprocess";
        const auto preprocess_start = std::chrono::steady_clock::now();
        storage = qiwu_spmv_preprocess(&input, &context, stream);
        if (!storage) {
            throw std::runtime_error("qiwu_spmv_preprocess returned null");
        }
        qiwu_spmv_check_cuda(
            cudaStreamSynchronize(stream),
            "synchronize candidate preprocess"
        );
        const auto preprocess_stop = std::chrono::steady_clock::now();
        const double preprocess_ms = std::chrono::duration<double, std::milli>(
            preprocess_stop - preprocess_start
        ).count();

        stage = "warmup";
        for (int iteration = 0; iteration < warmup; ++iteration) {
            qiwu_spmv_solve(storage, &context, stream);
        }
        qiwu_spmv_check_cuda(cudaGetLastError(), "warmup launch");
        qiwu_spmv_check_cuda(cudaStreamSynchronize(stream), "warmup synchronize");

        stage = "solve";
#if defined(KERNELPERF_SPMV_HOST_TIMING)
        const auto solve_start = std::chrono::steady_clock::now();
        for (int iteration = 0; iteration < iterations; ++iteration) {
            qiwu_spmv_solve(storage, &context, stream);
        }
        qiwu_spmv_check_cuda(cudaGetLastError(), "timed solve launch");
        qiwu_spmv_check_cuda(cudaDeviceSynchronize(), "synchronize host-timed solve");
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - solve_start
        ).count();
#else
        Event start;
        Event stop;
        qiwu_spmv_check_cuda(cudaEventRecord(start, stream), "record solve start");
        for (int iteration = 0; iteration < iterations; ++iteration) {
            qiwu_spmv_solve(storage, &context, stream);
        }
        qiwu_spmv_check_cuda(cudaGetLastError(), "timed solve launch");
        qiwu_spmv_check_cuda(cudaEventRecord(stop, stream), "record solve stop");
        qiwu_spmv_check_cuda(cudaEventSynchronize(stop), "synchronize solve stop");
        float elapsed_ms = 0.0f;
        qiwu_spmv_check_cuda(
            cudaEventElapsedTime(&elapsed_ms, start, stop),
            "measure solve elapsed time"
        );
#endif

        stage = "validate";
        // Additional correctness-only test: change x after preprocessing and
        // 25 solves on the original x. Preserve pointer identity to detect stale
        // output caches keyed by the device pointer. Never use this run's timing.
        const char* x_case_text = std::getenv("DIAGNOSTIC_X_CASE");
        if (!x_case_text || x_case_text[0] < '0' || x_case_text[0] > '2' || x_case_text[1] != 0)
            throw std::runtime_error("DIAGNOSTIC_X_CASE must be exactly 0, 1 or 2");
        const int x_case = x_case_text[0] - '0';
        if (x_case < 0 || x_case > 2)
            throw std::runtime_error("DIAGNOSTIC_X_CASE must be 0, 1 or 2");
        uint64_t x_state = 0x9e3779b97f4a7c15ULL;
        for (int64_t col = 0; col < matrix.cols; ++col) {
            x_state ^= x_state >> 12;
            x_state ^= x_state << 25;
            x_state ^= x_state >> 27;
            const uint64_t mixed = x_state * 2685821657736338717ULL;
            const int signed_value = static_cast<int>(mixed % 257ULL) - 128;
            host_x[static_cast<size_t>(col)] = x_case == 0 ? 0.0
                : (x_case == 1 ? static_cast<double>(signed_value) / 16.0
                   : (col % 2 == 0 ? 1.0 / 3.0 : -2.0 / 7.0));
        }
        expected = standard_spmv(matrix, host_x);
        qiwu_spmv_check_cuda(cudaMemcpyAsync(device_x.get(), host_x.data(),
            device_x.bytes(), cudaMemcpyHostToDevice, stream), "replace validation x");
        qiwu_spmv_check_cuda(cudaStreamSynchronize(stream), "synchronize replacement x");
        qiwu_spmv_check_cuda(
            cudaMemcpyAsync(
                device_y.get(), sentinel.data(), device_y.bytes(), cudaMemcpyHostToDevice, stream
            ),
            "reset y sentinel"
        );
        context.reset_output = false; // test ordinary solve semantics
        qiwu_spmv_solve(storage, &context, stream);
        context.reset_output = false;
        qiwu_spmv_check_cuda(cudaGetLastError(), "validation launch");
        std::vector<QiwuSpmvScalar> actual(static_cast<size_t>(matrix.rows));
        qiwu_spmv_check_cuda(
            cudaMemcpyAsync(
                actual.data(), device_y.get(), device_y.bytes(), cudaMemcpyDeviceToHost, stream
            ),
            "copy validation y"
        );
        qiwu_spmv_check_cuda(
            cudaStreamSynchronize(stream),
            "validation synchronize"
        );

        long double max_absolute_error = 0;
        long double max_relative_error = 0;
        long double max_normalized_error = 0;
        long double max_ulp_guard = 0;
        long double max_subnormal_guard = 0;
        size_t mismatch_count = 0;
        size_t noise_rows = 0;
        size_t subnormal_rows = 0;
        int64_t max_error_row = -1;
        int64_t max_error_nnz = 0;
        long double max_error_actual = 0;
        long double max_error_reference = 0;
        long double max_error_scale = 0;
        long double max_error_bound = 0;
        int64_t first_mismatch_row = -1;
        int64_t first_mismatch_nnz = 0;
        long double first_mismatch_actual = 0;
        long double first_mismatch_reference = 0;
        long double first_mismatch_scale = 0;
        long double first_mismatch_bound = 0;
        long double first_mismatch_absolute_error = 0;
        int64_t max_row_nnz = 0;
        const long double unit_roundoff = static_cast<long double>(
            std::numeric_limits<QiwuSpmvScalar>::epsilon()
        ) / 2.0L;
        const long double smallest_normal = static_cast<long double>(
            std::numeric_limits<QiwuSpmvScalar>::min()
        );
        const long double denorm_min = static_cast<long double>(
            std::numeric_limits<QiwuSpmvScalar>::denorm_min()
        );
        for (int64_t row = 0; row < matrix.rows; ++row) {
            const int32_t begin = matrix.row_offsets[static_cast<size_t>(row)];
            const int32_t end = matrix.row_offsets[static_cast<size_t>(row) + 1];
            const int64_t row_nnz = static_cast<int64_t>(end) - begin;
            max_row_nnz = std::max(max_row_nnz, row_nnz);
            const QiwuSpmvScalar actual_stored = actual[static_cast<size_t>(row)];
            const long double actual_value = static_cast<long double>(actual_stored);
            if (!std::isfinite(actual_value)) {
                ++mismatch_count;
                continue;
            }
            const long double reference = expected.values[static_cast<size_t>(row)];
            const long double absolute_error = std::abs(actual_value - reference);
            const long double expected_magnitude = std::abs(reference);
            const long double scale = expected.scales[static_cast<size_t>(row)];
            const long double normalized_error = scale > 0.0L
                ? absolute_error / scale
                : (absolute_error == 0.0L ? 0.0L : std::numeric_limits<long double>::infinity());
            const long double relative_error = absolute_error /
                std::max(expected_magnitude, std::numeric_limits<long double>::min());
            const long double row_condition = scale > 0.0L
                ? scale / std::max(expected_magnitude, std::numeric_limits<long double>::min())
                : 0.0L;
            const bool noise_row = scale > 0.0L &&
                row_condition * static_cast<long double>(row_nnz) * unit_roundoff >= 1.0L;
            if (noise_row) {
                ++noise_rows;
                continue;
            }
            if (absolute_error > max_absolute_error) {
                max_absolute_error = absolute_error;
                max_error_row = row;
                max_error_nnz = row_nnz;
                max_error_actual = actual_value;
                max_error_reference = reference;
                max_error_scale = scale;
            }
            max_relative_error = std::max(max_relative_error, relative_error);
            max_normalized_error = std::max(max_normalized_error, normalized_error);
            const long double row_bound = validation_safety_factor *
                static_cast<long double>(row_nnz) * unit_roundoff;
            const long double ulp_guard = 0.5L * output_ulp(reference);
            max_ulp_guard = std::max(max_ulp_guard, ulp_guard);
            const long double relative_bound = row_bound * scale;
            const bool subnormal_row =
                (scale > 0.0L && scale < smallest_normal) ||
                (expected_magnitude > 0.0L && expected_magnitude < smallest_normal);
            const long double subnormal_guard = subnormal_row
                ? static_cast<long double>(row_nnz) * denorm_min
                : 0.0L;
            if (subnormal_row) {
                ++subnormal_rows;
            }
            max_subnormal_guard = std::max(max_subnormal_guard, subnormal_guard);
            const long double absolute_bound =
                relative_bound + subnormal_guard + ulp_guard;
            if (absolute_error == max_absolute_error) {
                max_error_bound = absolute_bound;
            }
            if (absolute_error > absolute_bound) {
                if (first_mismatch_row < 0) {
                    first_mismatch_row = row;
                    first_mismatch_nnz = row_nnz;
                    first_mismatch_actual = actual_value;
                    first_mismatch_reference = reference;
                    first_mismatch_scale = scale;
                    first_mismatch_bound = absolute_bound;
                    first_mismatch_absolute_error = absolute_error;
                }
                ++mismatch_count;
            }
        }

        stage = "destroy";
        QiwuSpmvStorage* completed_storage = storage;
        storage = nullptr;
        try {
            qiwu_spmv_destroy(completed_storage, stream);
            qiwu_spmv_check_cuda(
                cudaStreamSynchronize(stream),
                "synchronize candidate destroy"
            );
        } catch (...) {
            device_row_offsets.release();
            device_column_indices.release();
            device_values.release();
            device_x.release();
            device_y.release();
            throw;
        }

        const double runtime_ms = static_cast<double>(elapsed_ms) / iterations;
        if (!std::isfinite(runtime_ms) || runtime_ms <= 0.0) {
            throw std::runtime_error("solve timing produced a non-positive runtime");
        }
        const double operations = 2.0 * static_cast<double>(matrix.values.size());
        const bool valid = mismatch_count == 0;
        int runtime_version = 0;
        int driver_version = 0;
        int cusparse_major = 0;
        int cusparse_minor = 0;
        int cusparse_patch = 0;
        cudaRuntimeGetVersion(&runtime_version);
        cudaDriverGetVersion(&driver_version);
#if !defined(QIWU_BACKEND_HIP)
        cusparseGetProperty(MAJOR_VERSION, &cusparse_major);
        cusparseGetProperty(MINOR_VERSION, &cusparse_minor);
        cusparseGetProperty(PATCH_LEVEL, &cusparse_patch);
#endif
        std::cout << std::setprecision(12)
                  << "{\"diagnostic_validation_only\":true,\"status\":\"ok\""
                  << ",\"preprocess_ms\":" << preprocess_ms
                  << ",\"runtime_ms\":" << runtime_ms
                  << ",\"operations\":" << operations
                  << ",\"valid\":" << (valid ? "true" : "false")
                  << ",\"metadata\":{\"dtype\":\"" << data_type_name() << "\""
                  << ",\"index_type\":\"int32\""
                  << ",\"actual_nnz\":" << matrix.values.size()
                  << ",\"declared_nnz\":" << matrix.declared_nnz
                  << ",\"complex_projected_to_real\":"
                  << (matrix.complex_projected_to_real ? "true" : "false")
                  << ",\"max_absolute_error\":";
        write_json_number(std::cout, max_absolute_error);
        std::cout << ",\"max_relative_error\":";
        write_json_number(std::cout, max_relative_error);
        std::cout << ",\"max_normalized_error\":";
        write_json_number(std::cout, max_normalized_error);
        std::cout
                  << ",\"mismatch_count\":" << mismatch_count
                  << ",\"validation_rule\":\"dynamic-row-bound-plus-subnormal-guard-plus-output-ulp\""
                  << ",\"validation_safety_factor\":" << validation_safety_factor
                  << ",\"unit_roundoff\":" << static_cast<double>(unit_roundoff)
                  << ",\"max_ulp_guard\":";
        write_json_number(std::cout, max_ulp_guard);
        std::cout
                  << ",\"max_subnormal_guard\":";
        write_json_number(std::cout, max_subnormal_guard);
        std::cout
                  << ",\"max_row_nnz\":" << max_row_nnz
                  << ",\"noise_rows\":" << noise_rows
                  << ",\"subnormal_rows\":" << subnormal_rows
                  << ",\"max_error_row\":" << max_error_row
                  << ",\"max_error_nnz\":" << max_error_nnz
                  << ",\"max_error_actual\":";
        write_json_number(std::cout, max_error_actual);
        std::cout << ",\"max_error_reference\":";
        write_json_number(std::cout, max_error_reference);
        std::cout << ",\"max_error_scale\":";
        write_json_number(std::cout, max_error_scale);
        std::cout << ",\"max_error_bound\":";
        write_json_number(std::cout, max_error_bound);
        std::cout
                  << ",\"first_mismatch_row\":" << first_mismatch_row
                  << ",\"first_mismatch_nnz\":" << first_mismatch_nnz
                  << ",\"first_mismatch_actual\":";
        write_json_number(std::cout, first_mismatch_actual);
        std::cout << ",\"first_mismatch_reference\":";
        write_json_number(std::cout, first_mismatch_reference);
        std::cout << ",\"first_mismatch_scale\":";
        write_json_number(std::cout, first_mismatch_scale);
        std::cout << ",\"first_mismatch_bound\":";
        write_json_number(std::cout, first_mismatch_bound);
        std::cout << ",\"first_mismatch_absolute_error\":";
        write_json_number(std::cout, first_mismatch_absolute_error);
        std::cout
                  << ",\"reference_precision\":\"" << reference_precision_name() << "\""
                  << ",\"output_precision\":\"" << data_type_name() << "\""
                  << ",\"warmup\":" << warmup
                  << ",\"iterations\":" << iterations
                  << ",\"gpu_runtime\":\"" << QIWU_GPU_BACKEND << "\""
#if !defined(QIWU_BACKEND_HIP)
                  << ",\"cuda_runtime_version\":" << runtime_version
                  << ",\"cuda_driver_version\":" << driver_version
                  << ",\"cusparse_version\":\"" << cusparse_major << "."
                  << cusparse_minor << "." << cusparse_patch << "\""
#else
                  << ",\"hip_runtime_version\":" << runtime_version
                  << ",\"hip_driver_version\":" << driver_version
#endif
                  << "}}" << std::endl;
#if defined(KERNELPERF_GHOST_CUDA)
        // GHOST's CUDA 12 teardown registers a second ownership path for its
        // global task/map state.  Each benchmark is a single-case process;
        // quick_exit preserves the flushed measurement while bypassing the
        // duplicate static cleanup that otherwise aborts with double-free.
        std::quick_exit(0);
#endif
        return 0;
    } catch (const std::exception& error) {
        const std::string primary_error = error.what();
        emit_failure(stage, primary_error, destroy_error);
        return 1;
    } catch (...) {
        emit_failure(stage, "unknown exception", destroy_error);
        return 1;
    }
}
