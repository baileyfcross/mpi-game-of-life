#include <mpi.h>

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GOL_DEAD  0u
#define GOL_ALIVE 1u

#define MPI_CHECK(call) do { \
    int _err = (call); \
    if (_err != MPI_SUCCESS) { \
        char errstr[MPI_MAX_ERROR_STRING]; \
        int errlen = 0; \
        MPI_Error_string(_err, errstr, &errlen); \
        fprintf(stderr, "MPI error %s:%d: %.*s\n", __FILE__, __LINE__, errlen, errstr); \
        MPI_Abort(MPI_COMM_WORLD, _err); \
    } \
} while (0)

typedef unsigned long long ticks;

typedef struct {
    int global_width;
    int global_height;
    int local_width;
    int local_height;
    int local_start_row;
    int rank;
    int nranks;
    int north;
    int south;
    int periodic;
} domain_t;

typedef struct {
    int width;
    int height;
    int generations;
    int periodic;
    int overlap_comm;
    int checkpoint_every;
    int use_random_init;
    unsigned int seed;
    int threads_x;
    int threads_y;
} options_t;

/* ===== CUDA-side entry points implemented in life_cuda.cu ===== */
extern int gpu_assign_device_for_rank(int rank);
extern int gpu_alloc_state(int local_width, int local_height, void** state_out);
extern int gpu_free_state(void* state);
extern int gpu_upload_full(void* state, const uint8_t* h_with_ghosts);
extern int gpu_download_full(void* state, uint8_t* h_with_ghosts);
extern int gpu_download_interior(void* state, uint8_t* h_with_ghosts);
extern int gpu_copy_boundary_rows_to_host(void* state, uint8_t* top_interior, uint8_t* bottom_interior, double* seconds_out);
extern int gpu_upload_ghost_rows_from_host(void* state, const uint8_t* top_ghost, const uint8_t* bottom_ghost, double* seconds_out);
extern int gpu_step_naive(void* state, int threads_x, int threads_y, double* seconds_out);
extern int gpu_step_interior(void* state, int start_row, int end_row, int threads_x, int threads_y, double* seconds_out);
extern int gpu_step_boundary(void* state, int threads_x, int threads_y, double* seconds_out);

/* IBM POWER9 System clock with 512MHZ resolution. */
static __inline__ ticks getticks(void)
{
    unsigned int tbl, tbu0, tbu1;

    do {
        __asm__ __volatile__("mftbu %0" : "=r"(tbu0));
        __asm__ __volatile__("mftb %0"  : "=r"(tbl));
        __asm__ __volatile__("mftbu %0" : "=r"(tbu1));
    } while (tbu0 != tbu1);

    return (((unsigned long long)tbu0) << 32) | tbl;
}

static inline double cycles_to_seconds(ticks cycles)
{
    return (double)cycles / 512000000.0;
}

static void usage(const char* prog)
{
    if (prog == NULL) prog = "life";
    fprintf(stderr,
            "Usage: %s [-W width] [-H height] [-G generations] [-i random|glider]\n"
            "          [-s seed] [-t threads_x] [-u threads_y] [-p periodic(0|1)]\n"
            "          [-o overlap(0|1)] [-c checkpoint_every]\n",
            prog);
}

static void set_default_options(options_t* opt)
{
    opt->width = 4096;
    opt->height = 4096;
    opt->generations = 200;
    opt->periodic = 1;
    opt->overlap_comm = 0;
    opt->checkpoint_every = 0;
    opt->use_random_init = 1;
    opt->seed = 12345u;
    opt->threads_x = 16;
    opt->threads_y = 16;
}

static int parse_int_arg(const char* arg, const char* name)
{
    char* end = NULL;
    errno = 0;
    long v = strtol(arg, &end, 10);
    if (errno != 0 || end == arg || *end != '\0') {
        fprintf(stderr, "Invalid value for %s: %s\n", name, arg);
        return -1;
    }
    return (int)v;
}

static int parse_args(int argc, char** argv, options_t* opt)
{
    set_default_options(opt);

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-W") && i + 1 < argc) {
            opt->width = parse_int_arg(argv[++i], "width");
        } else if (!strcmp(argv[i], "-H") && i + 1 < argc) {
            opt->height = parse_int_arg(argv[++i], "height");
        } else if (!strcmp(argv[i], "-G") && i + 1 < argc) {
            opt->generations = parse_int_arg(argv[++i], "generations");
        } else if (!strcmp(argv[i], "-p") && i + 1 < argc) {
            opt->periodic = parse_int_arg(argv[++i], "periodic");
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            opt->overlap_comm = parse_int_arg(argv[++i], "overlap_comm");
        } else if (!strcmp(argv[i], "-c") && i + 1 < argc) {
            opt->checkpoint_every = parse_int_arg(argv[++i], "checkpoint_every");
        } else if (!strcmp(argv[i], "-t") && i + 1 < argc) {
            opt->threads_x = parse_int_arg(argv[++i], "threads_x");
        } else if (!strcmp(argv[i], "-u") && i + 1 < argc) {
            opt->threads_y = parse_int_arg(argv[++i], "threads_y");
        } else if (!strcmp(argv[i], "-s") && i + 1 < argc) {
            opt->seed = (unsigned int)parse_int_arg(argv[++i], "seed");
        } else if (!strcmp(argv[i], "-i") && i + 1 < argc) {
            const char* mode = argv[++i];
            if (!strcmp(mode, "random")) {
                opt->use_random_init = 1;
            } else if (!strcmp(mode, "glider")) {
                opt->use_random_init = 0;
            } else {
                fprintf(stderr, "Unknown init mode: %s\n", mode);
                return 0;
            }
        } else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 0;
        }
    }

    if (opt->width <= 0 || opt->height <= 0 || opt->generations < 0 ||
        opt->threads_x <= 0 || opt->threads_y <= 0) {
        fprintf(stderr, "Arguments must be positive.\n");
        return 0;
    }
    return 1;
}

static void domain_init_1d_rows(domain_t* dom, int global_width, int global_height,
                                int rank, int nranks, int periodic)
{
    const int base_rows = global_height / nranks;
    const int rem = global_height % nranks;
    const int extra = (rank < rem) ? 1 : 0;
    const int start = rank * base_rows + ((rank < rem) ? rank : rem);

    dom->global_width = global_width;
    dom->global_height = global_height;
    dom->local_width = global_width;
    dom->local_height = base_rows + extra;
    dom->local_start_row = start;
    dom->rank = rank;
    dom->nranks = nranks;
    dom->periodic = periodic;
    dom->north = periodic ? ((rank == 0) ? (nranks - 1) : (rank - 1))
                          : ((rank == 0) ? MPI_PROC_NULL : (rank - 1));
    dom->south = periodic ? ((rank == nranks - 1) ? 0 : (rank + 1))
                          : ((rank == nranks - 1) ? MPI_PROC_NULL : (rank + 1));
}

static void init_board(uint8_t* h_current, const domain_t* dom, const options_t* opt)
{
    const int pitch = dom->local_width;
    memset(h_current, 0, (size_t)(dom->local_height + 2) * pitch * sizeof(uint8_t));

    if (opt->use_random_init) {
        unsigned int seed = opt->seed + (unsigned int)(dom->rank * 1337u);
        for (int y = 1; y <= dom->local_height; ++y) {
            for (int x = 0; x < dom->local_width; ++x) {
                seed = 1664525u * seed + 1013904223u;
                h_current[(size_t)y * pitch + x] = ((seed & 0x7u) == 0u) ? GOL_ALIVE : GOL_DEAD;
            }
        }
    } else {
        if (dom->local_start_row == 0 && dom->local_height >= 3 && dom->local_width >= 3) {
            h_current[(size_t)1 * pitch + 1] = GOL_ALIVE;
            h_current[(size_t)2 * pitch + 2] = GOL_ALIVE;
            h_current[(size_t)3 * pitch + 0] = GOL_ALIVE;
            h_current[(size_t)3 * pitch + 1] = GOL_ALIVE;
            h_current[(size_t)3 * pitch + 2] = GOL_ALIVE;
        }
    }
}

static void exchange_halos_blocking(const domain_t* dom,
                                    uint8_t* h_current,
                                    uint8_t* h_send_top,
                                    uint8_t* h_send_bottom,
                                    uint8_t* h_recv_top,
                                    uint8_t* h_recv_bottom)
{
    const int width = dom->local_width;
    const size_t pitch = (size_t)width;

    memcpy(h_send_top, h_current + pitch, width * sizeof(uint8_t));
    memcpy(h_send_bottom, h_current + (size_t)dom->local_height * pitch, width * sizeof(uint8_t));

    MPI_CHECK(MPI_Sendrecv(h_send_top, width, MPI_UNSIGNED_CHAR, dom->north, 100,
                           h_recv_bottom, width, MPI_UNSIGNED_CHAR, dom->south, 100,
                           MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    MPI_CHECK(MPI_Sendrecv(h_send_bottom, width, MPI_UNSIGNED_CHAR, dom->south, 200,
                           h_recv_top, width, MPI_UNSIGNED_CHAR, dom->north, 200,
                           MPI_COMM_WORLD, MPI_STATUS_IGNORE));

    if (dom->north != MPI_PROC_NULL) {
        memcpy(h_current, h_recv_top, width * sizeof(uint8_t));
    } else {
        memset(h_current, 0, width * sizeof(uint8_t));
    }

    if (dom->south != MPI_PROC_NULL) {
        memcpy(h_current + (size_t)(dom->local_height + 1) * pitch,
               h_recv_bottom,
               width * sizeof(uint8_t));
    } else {
        memset(h_current + (size_t)(dom->local_height + 1) * pitch,
               0,
               width * sizeof(uint8_t));
    }
}

static void exchange_halos_nonblocking(const domain_t* dom,
                                       uint8_t* h_current,
                                       uint8_t* h_send_top,
                                       uint8_t* h_send_bottom,
                                       uint8_t* h_recv_top,
                                       uint8_t* h_recv_bottom)
{
    const int width = dom->local_width;
    const size_t pitch = (size_t)width;
    MPI_Request reqs[4];

    memcpy(h_send_top, h_current + pitch, width * sizeof(uint8_t));
    memcpy(h_send_bottom, h_current + (size_t)dom->local_height * pitch, width * sizeof(uint8_t));

    MPI_CHECK(MPI_Irecv(h_recv_top, width, MPI_UNSIGNED_CHAR, dom->north, 200, MPI_COMM_WORLD, &reqs[0]));
    MPI_CHECK(MPI_Irecv(h_recv_bottom, width, MPI_UNSIGNED_CHAR, dom->south, 100, MPI_COMM_WORLD, &reqs[1]));
    MPI_CHECK(MPI_Isend(h_send_top, width, MPI_UNSIGNED_CHAR, dom->north, 100, MPI_COMM_WORLD, &reqs[2]));
    MPI_CHECK(MPI_Isend(h_send_bottom, width, MPI_UNSIGNED_CHAR, dom->south, 200, MPI_COMM_WORLD, &reqs[3]));
    MPI_CHECK(MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE));

    if (dom->north != MPI_PROC_NULL) {
        memcpy(h_current, h_recv_top, width * sizeof(uint8_t));
    } else {
        memset(h_current, 0, width * sizeof(uint8_t));
    }

    if (dom->south != MPI_PROC_NULL) {
        memcpy(h_current + (size_t)(dom->local_height + 1) * pitch,
               h_recv_bottom,
               width * sizeof(uint8_t));
    } else {
        memset(h_current + (size_t)(dom->local_height + 1) * pitch,
               0,
               width * sizeof(uint8_t));
    }
}

static int write_text_output_parallel(const char* path,
                                      const domain_t* dom,
                                      const uint8_t* h_current)
{
    MPI_File fh;
    const int rowchars = dom->global_width + 1;
    const size_t local_bytes = (size_t)dom->local_height * (size_t)rowchars;
    char* outbuf = (char*)malloc(local_bytes);
    if (outbuf == NULL) {
        fprintf(stderr, "Rank %d failed to allocate output buffer\n", dom->rank);
        return -1;
    }

    const size_t pitch = (size_t)dom->local_width;
    for (int y = 0; y < dom->local_height; ++y) {
        char* row = outbuf + (size_t)y * (size_t)rowchars;
        const uint8_t* src = h_current + (size_t)(y + 1) * pitch;
        for (int x = 0; x < dom->local_width; ++x) {
            row[x] = src[x] ? 'O' : '.';
        }
        row[dom->global_width] = '\n';
    }

    const MPI_Offset offset = (MPI_Offset)dom->local_start_row * rowchars;
    MPI_CHECK(MPI_File_open(MPI_COMM_WORLD, path,
                            MPI_MODE_CREATE | MPI_MODE_WRONLY,
                            MPI_INFO_NULL, &fh));
    MPI_CHECK(MPI_File_set_size(fh, (MPI_Offset)dom->global_height * rowchars));
    MPI_CHECK(MPI_File_write_at_all(fh, offset, outbuf, (int)local_bytes, MPI_CHAR, MPI_STATUS_IGNORE));
    MPI_CHECK(MPI_File_close(&fh));

    free(outbuf);
    return 0;
}

int main(int argc, char** argv)
{
    int finalized = 0;
    int rank = 0;
    int nranks = 1;
    int local_success = 1;
    int global_success = 1;

    options_t opt;
    domain_t dom;

    uint8_t* h_current = NULL;
    uint8_t* h_send_top = NULL;
    uint8_t* h_send_bottom = NULL;
    uint8_t* h_recv_top = NULL;
    uint8_t* h_recv_bottom = NULL;
    void* gpu_state = NULL;

    ticks start = 0, finish = 0;
    double seconds = 0.0;

    MPI_CHECK(MPI_Init(&argc, &argv));
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &nranks));

    if (!parse_args(argc, argv, &opt)) {
        if (rank == 0) usage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    domain_init_1d_rows(&dom, opt.width, opt.height, rank, nranks, opt.periodic);

    if (gpu_assign_device_for_rank(rank) != 0) {
        fprintf(stderr, "Rank %d failed to assign GPU device\n", rank);
        local_success = 0;
        goto finish_run;
    }

    {
        const size_t pitch = (size_t)dom.local_width;
        const size_t total_cells = (size_t)(dom.local_height + 2) * pitch;
        const size_t total_bytes = total_cells * sizeof(uint8_t);
        const size_t row_bytes = pitch * sizeof(uint8_t);

        h_current = (uint8_t*)malloc(total_bytes);
        h_send_top = (uint8_t*)malloc(row_bytes);
        h_send_bottom = (uint8_t*)malloc(row_bytes);
        h_recv_top = (uint8_t*)malloc(row_bytes);
        h_recv_bottom = (uint8_t*)malloc(row_bytes);

        if (h_current == NULL || h_send_top == NULL || h_send_bottom == NULL ||
            h_recv_top == NULL || h_recv_bottom == NULL) {
            fprintf(stderr, "Rank %d failed host allocation\n", rank);
            local_success = 0;
            goto finish_run;
        }

        init_board(h_current, &dom, &opt);

        if (gpu_alloc_state(dom.local_width, dom.local_height, &gpu_state) != 0) {
            fprintf(stderr, "Rank %d failed gpu_alloc_state\n", rank);
            local_success = 0;
            goto finish_run;
        }

        if (gpu_upload_full(gpu_state, h_current) != 0) {
            fprintf(stderr, "Rank %d failed gpu_upload_full\n", rank);
            local_success = 0;
            goto finish_run;
        }

        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        start = getticks();

        for (int gen = 1; gen <= opt.generations; ++gen) {
            double copy_seconds = 0.0;
            double kernel_seconds = 0.0;
            (void)copy_seconds;
            (void)kernel_seconds;

            if (gpu_copy_boundary_rows_to_host(gpu_state,
                                               h_current + pitch,
                                               h_current + (size_t)dom.local_height * pitch,
                                               &copy_seconds) != 0) {
                fprintf(stderr, "Rank %d failed gpu_copy_boundary_rows_to_host at generation %d\n", rank, gen);
                local_success = 0;
                break;
            }

            if (opt.overlap_comm && dom.local_height > 2) {
                if (gpu_step_interior(gpu_state, 2, dom.local_height - 1,
                                      opt.threads_x, opt.threads_y,
                                      &kernel_seconds) != 0) {
                    fprintf(stderr, "Rank %d failed gpu_step_interior at generation %d\n", rank, gen);
                    local_success = 0;
                    break;
                }

                exchange_halos_nonblocking(&dom, h_current,
                                           h_send_top, h_send_bottom,
                                           h_recv_top, h_recv_bottom);

                if (gpu_upload_ghost_rows_from_host(gpu_state,
                                                    h_current,
                                                    h_current + (size_t)(dom.local_height + 1) * pitch,
                                                    &copy_seconds) != 0) {
                    fprintf(stderr, "Rank %d failed gpu_upload_ghost_rows_from_host at generation %d\n", rank, gen);
                    local_success = 0;
                    break;
                }

                if (gpu_step_boundary(gpu_state, opt.threads_x, opt.threads_y, &kernel_seconds) != 0) {
                    fprintf(stderr, "Rank %d failed gpu_step_boundary at generation %d\n", rank, gen);
                    local_success = 0;
                    break;
                }
            } else {
                exchange_halos_blocking(&dom, h_current,
                                        h_send_top, h_send_bottom,
                                        h_recv_top, h_recv_bottom);

                if (gpu_upload_ghost_rows_from_host(gpu_state,
                                                    h_current,
                                                    h_current + (size_t)(dom.local_height + 1) * pitch,
                                                    &copy_seconds) != 0) {
                    fprintf(stderr, "Rank %d failed gpu_upload_ghost_rows_from_host at generation %d\n", rank, gen);
                    local_success = 0;
                    break;
                }

                if (gpu_step_naive(gpu_state, opt.threads_x, opt.threads_y, &kernel_seconds) != 0) {
                    fprintf(stderr, "Rank %d failed gpu_step_naive at generation %d\n", rank, gen);
                    local_success = 0;
                    break;
                }
            }

            if (local_success && opt.checkpoint_every > 0 && (gen % opt.checkpoint_every) == 0) {
                if (gpu_download_interior(gpu_state, h_current) != 0) {
                    fprintf(stderr, "Rank %d failed gpu_download_interior at checkpoint generation %d\n", rank, gen);
                    local_success = 0;
                    break;
                }

                if (write_text_output_parallel("lifeout.out", &dom, h_current) != 0) {
                    fprintf(stderr, "Rank %d failed checkpoint write at generation %d\n", rank, gen);
                    local_success = 0;
                    break;
                }
            }
        }

        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        finish = getticks();
        seconds = cycles_to_seconds(finish - start);

        if (local_success) {
            if (gpu_download_interior(gpu_state, h_current) != 0) {
                fprintf(stderr, "Rank %d failed final gpu_download_interior\n", rank);
                local_success = 0;
            } else if (write_text_output_parallel("lifeout.out", &dom, h_current) != 0) {
                fprintf(stderr, "Rank %d failed final write_text_output_parallel\n", rank);
                local_success = 0;
            }
        }
    }

finish_run:
    MPI_CHECK(MPI_Allreduce(&local_success, &global_success, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));

    if (rank == 0) {
        const char* init_mode = opt.use_random_init ? "random" : "glider";
        printf("%d,%d,%d,%s,%d,%d,%d,%.6f,%s\n",
               opt.width,
               opt.height,
               opt.generations,
               init_mode,
               opt.overlap_comm,
               opt.checkpoint_every,
               nranks,
               seconds,
               global_success ? "Success" : "Error");
        fflush(stdout);
    }

    gpu_free_state(gpu_state);
    free(h_current);
    free(h_send_top);
    free(h_send_bottom);
    free(h_recv_top);
    free(h_recv_bottom);

    MPI_Finalize();
    finalized = 1;

    return global_success ? 0 : 1;
}