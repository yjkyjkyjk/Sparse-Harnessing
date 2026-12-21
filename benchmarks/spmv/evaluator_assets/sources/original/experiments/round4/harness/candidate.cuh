#include "candidate_api.cuh"
#include <climits>

namespace ROUND4_CANDIDATE_NAMESPACE {
struct Plan {
    round4_api::Buffer<int> row_ptr, columns;
    round4_api::Buffer<float> values;
    int rows = 0;
};
inline const char* name() { return "original_csr_one_thread_per_row_b128"; }
__global__ void original_csr_kernel(
        int rows, const int* row_ptr, const int* columns,
        const float* values, const float* x, float* y) {
    const long long row = static_cast<long long>(blockIdx.x) * 128 + threadIdx.x;
    if (row >= rows) return;
    float sum = 0;
    for (int j = row_ptr[row]; j < row_ptr[row + 1]; ++j)
        sum = __fmaf_rn(values[j], x[columns[j]], sum);
    y[row] = sum;
}
inline Plan prepare(const spmv::Matrix& a, cudaStream_t stream) {
    if (a.rows < 0 || a.cols < 0 ||
        a.row_ptr.size() != static_cast<size_t>(a.rows) + 1 ||
        a.col_idx.size() != a.values.size() || a.values.size() > INT_MAX ||
        a.row_ptr.front() != 0 || a.row_ptr.back() != static_cast<int>(a.values.size()))
        throw std::invalid_argument("invalid original CSR dimensions or endpoints");
    for (int r = 0; r < a.rows; ++r)
        if (a.row_ptr[r] < 0 || a.row_ptr[r+1] < a.row_ptr[r] ||
            a.row_ptr[r+1] > static_cast<int>(a.values.size()))
            throw std::invalid_argument("invalid original CSR row interval");
    for (int c : a.col_idx)
        if (c < 0 || c >= a.cols) throw std::invalid_argument("invalid original CSR column");
    Plan p;
    p.rows = a.rows;
    p.row_ptr.upload(a.row_ptr, stream);
    p.columns.upload(a.col_idx, stream);
    p.values.upload(a.values, stream);
    round4_api::check(cudaStreamSynchronize(stream), "original CSR uploads");
    return p;
}
inline cudaError_t execute(const Plan& p, const float* x, float* y, cudaStream_t stream) {
    if (!p.rows) return cudaSuccess;
    original_csr_kernel<<<(static_cast<long long>(p.rows)+127)/128,128,0,stream>>>(
        p.rows,p.row_ptr.data,p.columns.data,p.values.data,x,y);
    return cudaGetLastError();
}
}
