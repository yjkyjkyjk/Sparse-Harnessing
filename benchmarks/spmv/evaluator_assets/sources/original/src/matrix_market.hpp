#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace spmv {

struct Matrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<float> values;
};

namespace matrix_market_detail {

inline bool space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' ||
           c == '\v' || c == '\f';
}

inline std::string lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

struct Reader {
    const std::string& path;
    std::ifstream input;
    std::size_t line_number = 0;
    std::string line;

    explicit Reader(const std::string& p) : path(p), input(p) {
        if (!input) fail("cannot open file");
    }

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error("Matrix Market '" + path + "', line " +
                                 std::to_string(line_number) + ": " + message);
    }

    bool next_line() {
        if (std::getline(input, line)) {
            ++line_number;
            return true;
        }
        if (input.bad()) fail("I/O error while reading file");
        return false;
    }

    bool next_record() {
        while (next_line()) {
            const char* p = line.c_str();
            while (space(*p)) ++p;
            if (*p != '\0' && *p != '%') return true;
        }
        return false;
    }

    static void skip_space(const char*& p) {
        while (space(*p)) ++p;
    }

    long long integer(const char*& p, const char* name) const {
        skip_space(p);
        const char* start = p;
        char* end = nullptr;
        errno = 0;
        const long long value = std::strtoll(start, &end, 10);
        if (start == end || errno == ERANGE ||
            (*end != '\0' && *end != '%' && !space(*end))) {
            fail(std::string("invalid integer ") + name);
        }
        p = end;
        return value;
    }

    double real(const char*& p) const {
        skip_space(p);
        const char* start = p;
        char* end = nullptr;
        errno = 0;
        const double value = std::strtod(start, &end);
        if (start == end || !std::isfinite(value) ||
            (*end != '\0' && *end != '%' && !space(*end))) {
            fail("invalid or non-finite real value");
        }
        // Keep representable subnormal doubles; do not silently turn a nonzero
        // input into zero when it is below the representable FP64 range.
        if (errno == ERANGE && value == 0.0) fail("real value underflows FP64");
        p = end;
        return value;
    }

    void end_record(const char* p) const {
        skip_space(p);
        if (*p != '\0' && *p != '%') fail("unexpected extra field(s)");
    }
};

struct Entry {
    int row;
    int col;
    double value;
};

}  // namespace matrix_market_detail

// Load coordinate Matrix Market into sorted, duplicate-free, zero-based CSR.
// Explicit zero entries (including duplicate sums that cancel) are retained.
// General rectangular matrices and square symmetric/skew-symmetric matrices
// are supported. The returned values retain the file's FP64 numerical values;
// only pattern matrices receive implicit values of 1.
inline Matrix load_matrix_market(const std::string& path) {
    using namespace matrix_market_detail;
    Reader reader(path);
    if (!reader.next_line()) reader.fail("missing Matrix Market header");

    std::istringstream header(reader.line);
    std::string banner, object, format, field, symmetry, extra;
    if (!(header >> banner >> object >> format >> field >> symmetry) ||
        (header >> extra)) {
        reader.fail("expected '%%MatrixMarket matrix coordinate FIELD SYMMETRY'");
    }
    banner = lower(banner);
    object = lower(object);
    format = lower(format);
    field = lower(field);
    symmetry = lower(symmetry);
    if (banner != "%%matrixmarket" || object != "matrix" ||
        format != "coordinate") {
        reader.fail("only Matrix Market matrix coordinate format is supported");
    }
    if (field != "real" && field != "integer" && field != "pattern") {
        reader.fail("unsupported field '" + field + "' (expected real, integer, or pattern)");
    }
    if (symmetry != "general" && symmetry != "symmetric" &&
        symmetry != "skew-symmetric") {
        reader.fail("unsupported symmetry '" + symmetry + "'");
    }
    if (!reader.next_record()) reader.fail("missing matrix dimensions");
    const char* p = reader.line.c_str();
    const long long rows = reader.integer(p, "row count");
    const long long cols = reader.integer(p, "column count");
    const long long stored_nnz = reader.integer(p, "entry count");
    reader.end_record(p);
    if (rows < 0 || cols < 0 || stored_nnz < 0) {
        reader.fail("dimensions and entry count must be nonnegative");
    }
    if (rows > INT_MAX || cols > INT_MAX || stored_nnz > INT_MAX) {
        reader.fail("dimensions or entry count exceed 32-bit CSR index range");
    }
    if (symmetry != "general" && rows != cols) {
        reader.fail("symmetric/skew-symmetric matrix must be square");
    }
    if ((rows == 0 || cols == 0) && stored_nnz != 0) {
        reader.fail("a zero-sized matrix cannot contain entries");
    }

    std::vector<Entry> entries;
    // Bound the initial allocation so a malformed/truncated large header does
    // not allocate its claimed full size before any entries have been read.
    const std::size_t initial = static_cast<std::size_t>(stored_nnz);
    entries.reserve(std::min<std::size_t>(initial, 1u << 20));
    const auto append = [&](int row, int col, double value) {
        if (entries.size() == static_cast<std::size_t>(INT_MAX)) {
            reader.fail("expanded entry count exceeds 32-bit CSR index range");
        }
        entries.push_back({row, col, value});
    };

    for (long long i = 0; i < stored_nnz; ++i) {
        if (!reader.next_record()) {
            reader.fail("truncated matrix: expected " + std::to_string(stored_nnz) +
                        " entries, read " + std::to_string(i));
        }
        p = reader.line.c_str();
        const long long row = reader.integer(p, "row index");
        const long long col = reader.integer(p, "column index");
        if (row < 1 || row > rows || col < 1 || col > cols) {
            reader.fail("coordinate (" + std::to_string(row) + ", " +
                        std::to_string(col) + ") is outside matrix dimensions");
        }
        double value = 1.0;
        if (field == "real") value = reader.real(p);
        if (field == "integer") value = static_cast<double>(reader.integer(p, "value"));
        reader.end_record(p);
        if (symmetry == "skew-symmetric" && row == col && value != 0.0) {
            reader.fail("skew-symmetric diagonal must be zero");
        }
        append(static_cast<int>(row - 1), static_cast<int>(col - 1), value);
        if (symmetry != "general" && row != col) {
            append(static_cast<int>(col - 1), static_cast<int>(row - 1),
                   symmetry == "skew-symmetric" ? -value : value);
        }
    }
    if (reader.next_record()) reader.fail("more entries than declared in dimensions");

    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.row < b.row || (a.row == b.row && a.col < b.col);
    });
    // Merge duplicates in place before allocating the final CSR arrays.
    std::size_t unique = 0;
    for (std::size_t i = 0; i < entries.size();) {
        const int row = entries[i].row;
        const int col = entries[i].col;
        long double sum = 0.0L;
        do {
            sum += static_cast<long double>(entries[i].value);
            ++i;
        } while (i < entries.size() && entries[i].row == row && entries[i].col == col);
        const double value = static_cast<double>(sum);
        if (!std::isfinite(value)) {
            reader.fail("duplicate sum overflows FP64 at coordinate (" +
                        std::to_string(row + 1) + ", " + std::to_string(col + 1) + ")");
        }
        entries[unique++] = {row, col, value};
    }

    Matrix result;
    result.rows = static_cast<int>(rows);
    result.cols = static_cast<int>(cols);
    result.row_ptr.assign(static_cast<std::size_t>(rows) + 1, 0);
    result.col_idx.resize(unique);
    result.values.resize(unique);
    for (std::size_t i = 0; i < unique; ++i) {
        ++result.row_ptr[static_cast<std::size_t>(entries[i].row) + 1];
        result.col_idx[i] = entries[i].col;
        result.values[i] = entries[i].value;
    }
    for (std::size_t i = 1; i < result.row_ptr.size(); ++i) {
        result.row_ptr[i] += result.row_ptr[i - 1];
    }
    return result;
}

}  // namespace spmv
