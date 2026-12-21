// Measurement adapter only. The generated header and historical API are unchanged.
#include <qiwu/spmv_plugin.cuh>
#include <climits>
#include <memory>
#define ROUND4_CANDIDATE_NAMESPACE diagnostic_candidate
#include "candidate.cuh"
#undef ROUND4_CANDIDATE_NAMESPACE

#if defined(QIWU_SPMV_FP64)
#error "The adapted candidate contract requires FP32."
#endif

struct QiwuSpmvStorage {
    diagnostic_candidate::Plan plan;
    explicit QiwuSpmvStorage(diagnostic_candidate::Plan&& p) : plan(std::move(p)) {}
};

extern "C" QiwuSpmvStorage* qiwu_spmv_preprocess(
    const QiwuSpmvCsrInput* input, const QiwuSpmvExecutionContext*, QiwuSpmvStream stream
) {
    if (!input || input->data_type != QiwuSpmvDataType::fp32 ||
        input->rows < 0 || input->rows > INT_MAX || input->cols < 0 || input->cols > INT_MAX ||
        input->nnz < 0 || input->nnz > INT_MAX || !input->host_row_offsets ||
        (input->nnz && (!input->host_column_indices || !input->host_values)))
        throw std::invalid_argument("Invalid FP32 CSR for adapted candidate ABI");
    // The official loader owns these arrays. Copy into the original Matrix type;
    // the copy and all candidate prepare work are inside official preprocess_ms.
    spmv::Matrix matrix;
    matrix.rows = static_cast<int>(input->rows);
    matrix.cols = static_cast<int>(input->cols);
    matrix.row_ptr.assign(input->host_row_offsets, input->host_row_offsets + input->rows + 1);
    if (input->nnz) {
        matrix.col_idx.assign(input->host_column_indices, input->host_column_indices + input->nnz);
        matrix.values.assign(input->host_values, input->host_values + input->nnz);
    }
    auto plan = diagnostic_candidate::prepare(matrix, stream);
    // Preserve staging lifetime even if a candidate forgot its contract's upload sync.
    round4_api::check(cudaStreamSynchronize(stream), "adapter prepare synchronization");
    return new QiwuSpmvStorage(std::move(plan));
}

extern "C" void qiwu_spmv_solve(
    QiwuSpmvStorage* storage, const QiwuSpmvExecutionContext* context, QiwuSpmvStream stream
) {
    // No reset/caching/algorithm selection: exactly one unchanged complete execute.
    round4_api::check(diagnostic_candidate::execute(
        storage->plan, context->device_x, context->device_y, stream), "candidate execute");
}

extern "C" void qiwu_spmv_destroy(QiwuSpmvStorage* storage, QiwuSpmvStream stream) {
    round4_api::check(cudaStreamSynchronize(stream), "adapter destroy synchronization");
    delete storage;
}
