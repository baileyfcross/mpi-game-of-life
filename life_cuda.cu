#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GOL_DEAD  0u
#define GOL_ALIVE 1u

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return -1; \
    } \
} while (0)

typedef struct {
    int width;
    int local_height;
    size_t pitch;
    size_t total_cells;
    uint8_t* d_current;
    uint8_t* d_next;
    cudaStream_t stream;
} gpu_state_t;

static inline double elapsed_seconds(cudaEvent_t start, cudaEvent_t stop)
{
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return (double)ms / 1000.0;
}

__global__ static void gol_step_range_kernel(const uint8_t* current,
                                             uint8_t* next,
                                             int width,
                                             int start_row,
                                             int end_row)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + start_row;

    if (x >= width || y > end_row) {
        return;
    }

    const int xm1 = (x == 0) ? (width - 1) : (x - 1);
    const int xp1 = (x == width - 1) ? 0 : (x + 1);
    const int idx = y * width + x;
    const int idxN = (y - 1) * width;
    const int idxS = (y + 1) * width;

    const int neighbors =
        current[idxN + xm1] + current[idxN + x] + current[idxN + xp1] +
        current[idx  + xm1]                      + current[idx  + xp1] +
        current[idxS + xm1] + current[idxS + x] + current[idxS + xp1];

    const uint8_t alive = current[idx];
    next[idx] = (neighbors == 3 || (alive && neighbors == 2)) ? GOL_ALIVE : GOL_DEAD;
}

static int launch_range(gpu_state_t* st,
                        int start_row,
                        int end_row,
                        int threads_x,
                        int threads_y,
                        double* seconds_out)
{
    if (start_row > end_row) {
        if (seconds_out) *seconds_out = 0.0;
        return 0;
    }

    const dim3 block((unsigned)threads_x, (unsigned)threads_y);
    const dim3 grid((unsigned)((st->width + threads_x - 1) / threads_x),
                    (unsigned)(((end_row - start_row + 1) + threads_y - 1) / threads_y));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, st->stream));

    gol_step_range_kernel<<<grid, block, 0, st->stream>>>(st->d_current, st->d_next,
                                                           st->width, start_row, end_row);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1, st->stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    if (seconds_out) *seconds_out = elapsed_seconds(ev0, ev1);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return 0;
}

extern "C" int gpu_assign_device_for_rank(int rank)
{
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        fprintf(stderr, "No CUDA devices available for rank %d\n", rank);
        return -1;
    }
    CUDA_CHECK(cudaSetDevice(rank % device_count));
    return 0;
}

extern "C" int gpu_alloc_state(int local_width, int local_height, void** state_out)
{
    gpu_state_t* st = (gpu_state_t*)malloc(sizeof(gpu_state_t));
    if (st == NULL) {
        fprintf(stderr, "Failed to allocate gpu_state_t\n");
        return -1;
    }

    st->width = local_width;
    st->local_height = local_height;
    st->pitch = (size_t)local_width;
    st->total_cells = (size_t)(local_height + 2) * st->pitch;
    st->d_current = NULL;
    st->d_next = NULL;

    CUDA_CHECK(cudaMalloc((void**)&st->d_current, st->total_cells * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc((void**)&st->d_next, st->total_cells * sizeof(uint8_t)));
    CUDA_CHECK(cudaStreamCreate(&st->stream));
    CUDA_CHECK(cudaMemset(st->d_current, 0, st->total_cells * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(st->d_next, 0, st->total_cells * sizeof(uint8_t)));

    *state_out = st;
    return 0;
}

extern "C" int gpu_free_state(void* state)
{
    gpu_state_t* st = (gpu_state_t*)state;
    if (st == NULL) return 0;
    cudaFree(st->d_current);
    cudaFree(st->d_next);
    cudaStreamDestroy(st->stream);
    free(st);
    return 0;
}

extern "C" int gpu_upload_full(void* state, const uint8_t* h_with_ghosts)
{
    gpu_state_t* st = (gpu_state_t*)state;
    CUDA_CHECK(cudaMemcpy(st->d_current, h_with_ghosts,
                          st->total_cells * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(st->d_next, 0, st->total_cells * sizeof(uint8_t)));
    return 0;
}

extern "C" int gpu_download_full(void* state, uint8_t* h_with_ghosts)
{
    gpu_state_t* st = (gpu_state_t*)state;
    CUDA_CHECK(cudaMemcpy(h_with_ghosts, st->d_current,
                          st->total_cells * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int gpu_download_interior(void* state, uint8_t* h_with_ghosts)
{
    gpu_state_t* st = (gpu_state_t*)state;
    CUDA_CHECK(cudaMemcpy(h_with_ghosts + st->pitch,
                          st->d_current + st->pitch,
                          (size_t)st->local_height * st->pitch * sizeof(uint8_t),
                          cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int gpu_copy_boundary_rows_to_host(void* state,
                                                uint8_t* top_interior,
                                                uint8_t* bottom_interior,
                                                double* seconds_out)
{
    gpu_state_t* st = (gpu_state_t*)state;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, st->stream));

    CUDA_CHECK(cudaMemcpyAsync(top_interior,
                               st->d_current + st->pitch,
                               st->pitch * sizeof(uint8_t),
                               cudaMemcpyDeviceToHost,
                               st->stream));
    CUDA_CHECK(cudaMemcpyAsync(bottom_interior,
                               st->d_current + (size_t)st->local_height * st->pitch,
                               st->pitch * sizeof(uint8_t),
                               cudaMemcpyDeviceToHost,
                               st->stream));

    CUDA_CHECK(cudaEventRecord(ev1, st->stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    if (seconds_out) *seconds_out = elapsed_seconds(ev0, ev1);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return 0;
}

extern "C" int gpu_upload_ghost_rows_from_host(void* state,
                                                 const uint8_t* top_ghost,
                                                 const uint8_t* bottom_ghost,
                                                 double* seconds_out)
{
    gpu_state_t* st = (gpu_state_t*)state;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, st->stream));

    CUDA_CHECK(cudaMemcpyAsync(st->d_current,
                               top_ghost,
                               st->pitch * sizeof(uint8_t),
                               cudaMemcpyHostToDevice,
                               st->stream));
    CUDA_CHECK(cudaMemcpyAsync(st->d_current + (size_t)(st->local_height + 1) * st->pitch,
                               bottom_ghost,
                               st->pitch * sizeof(uint8_t),
                               cudaMemcpyHostToDevice,
                               st->stream));

    CUDA_CHECK(cudaEventRecord(ev1, st->stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    if (seconds_out) *seconds_out = elapsed_seconds(ev0, ev1);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return 0;
}

extern "C" int gpu_step_naive(void* state, int threads_x, int threads_y, double* seconds_out)
{
    gpu_state_t* st = (gpu_state_t*)state;
    int rc = launch_range(st, 1, st->local_height, threads_x, threads_y, seconds_out);
    if (rc != 0) return rc;
    uint8_t* tmp = st->d_current;
    st->d_current = st->d_next;
    st->d_next = tmp;
    return 0;
}

extern "C" int gpu_step_interior(void* state,
                                   int start_row,
                                   int end_row,
                                   int threads_x,
                                   int threads_y,
                                   double* seconds_out)
{
    gpu_state_t* st = (gpu_state_t*)state;
    if (start_row < 1) start_row = 1;
    if (end_row > st->local_height) end_row = st->local_height;
    return launch_range(st, start_row, end_row, threads_x, threads_y, seconds_out);
}

extern "C" int gpu_step_boundary(void* state, int threads_x, int threads_y, double* seconds_out)
{
    gpu_state_t* st = (gpu_state_t*)state;
    double s0 = 0.0, s1 = 0.0;
    int rc = launch_range(st, 1, 1, threads_x, threads_y, &s0);
    if (rc != 0) return rc;
    if (st->local_height > 1) {
        rc = launch_range(st, st->local_height, st->local_height, threads_x, threads_y, &s1);
        if (rc != 0) return rc;
    }
    if (seconds_out) *seconds_out = s0 + s1;
    uint8_t* tmp = st->d_current;
    st->d_current = st->d_next;
    st->d_next = tmp;
    return 0;
}
