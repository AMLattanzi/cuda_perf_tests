#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <nvtx3/nvToolsExtCudaRt.h>

#define TILEX 32
#define TILEY 32

// Abort on any CUDA error (errors are otherwise silent and sticky)
#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",            \
                         cudaGetErrorString(err), __FILE__, __LINE__);  \
            std::exit(EXIT_FAILURE);                                    \
        }                                                               \
    } while (0)

// data layout is ptr(row,col)
__global__
void
multByTwo (int nrow,
           int ncol,
           double *data)
{
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    if (col < ncol && row < nrow) {
        data[ncol*row + col] *= 2.0;
    }
}

int
main ()
{
    // Number of streams
    const int nstream = 2;
    cudaStream_t streams[nstream];

    // Matrix size on stream
    int nrows  = 1<<12;
    int ncols  = 1<<12;
    size_t ncells = (size_t)nrows * ncols;
    size_t sizes  = ncells * sizeof(double);

    // Matrix size total (streams split the matrix by rows)
    int nrow     = nrows * nstream;
    int ncol     = ncols;
    size_t ncell = ncells * nstream;
    size_t size  = ncell  * sizeof(double);

    // Pinned host memory (required for async copies to overlap)
    double *h_mat;
    CUDA_CHECK(cudaMallocHost((void**)&h_mat, size));

    // Initialize host data
    for (size_t idx(0); idx < ncell; ++idx) {
        h_mat[idx] = (double)idx;
    }

    // Device data w/out streams
    double* d_mat;
    CUDA_CHECK(cudaMalloc((void**)&d_mat, size));

    // Warm up (module load, etc.) so it does not pollute the first timing
    nvtxRangePushA("Warmup");
    {
        dim3 block(TILEX,TILEY);
        dim3 grid((ncol + TILEX - 1)/TILEX, (nrow + TILEY - 1)/TILEY);
        multByTwo<<<grid, block>>>(nrow, ncol, d_mat);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    nvtxRangePop();

    // Start timer
    CUDA_CHECK(cudaDeviceSynchronize());
    auto start = std::chrono::high_resolution_clock::now();

    // NO STREAMS: Copy H2D, kernel, copy D2H
    //==============================================================
    nvtxRangePushA("No Streams");
    CUDA_CHECK(cudaMemcpy(d_mat, h_mat, size, cudaMemcpyHostToDevice));
    dim3 block(TILEX,TILEY);
    dim3 grid((ncol + TILEX - 1)/TILEX, (nrow + TILEY - 1)/TILEY);
    multByTwo<<<grid, block>>>(nrow, ncol, d_mat);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_mat, d_mat, size, cudaMemcpyDeviceToHost));

    // Sync device and host
    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "No concurrency compute time (ms): "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
              << std::endl;


    // Create non-blocking streams and allocate on device
    double *d_mats[nstream];
    for (int istream(0); istream < nstream; ++istream) {
        std::string stream_name = "Stream" + std::to_string(istream);
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[istream], cudaStreamNonBlocking));
        nvtxNameCudaStreamA(streams[istream], stream_name.c_str());
        CUDA_CHECK(cudaMalloc((void**)&d_mats[istream], sizes));
    }

    // Start timer
    CUDA_CHECK(cudaDeviceSynchronize());
    start = std::chrono::high_resolution_clock::now();

    // USE STREAMS: Copy H2D, kernel, copy D2H
    //==============================================================
    nvtxRangePushA("Concurrent Streams Type 1");
    for (int istream(0); istream < nstream; ++istream) {
        CUDA_CHECK(cudaMemcpyAsync(d_mats[istream], h_mat + istream * ncells,
                                   sizes, cudaMemcpyHostToDevice, streams[istream]));
        dim3 blocks(TILEX,TILEY);
        dim3 grids((ncols + TILEX - 1)/TILEX, (nrows + TILEY - 1)/TILEY);
        multByTwo<<<grids, blocks, 0, streams[istream]>>>(nrows, ncols, d_mats[istream]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(h_mat + istream * ncells, d_mats[istream],
                                   sizes, cudaMemcpyDeviceToHost, streams[istream]));
    }

    // Sync host and device
    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();
    end = std::chrono::high_resolution_clock::now();
    std::cout << "With concurrency type 1 compute time (ms): "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
              << std::endl;


    // Start timer
    CUDA_CHECK(cudaDeviceSynchronize());
    start = std::chrono::high_resolution_clock::now();

    // USE STREAMS: Copy H2D, kernel, copy D2H (offset into dmat)
    //==============================================================
    nvtxRangePushA("Concurrent Streams Type 2");
    for (int istream(0); istream < nstream; ++istream) {
        size_t offset = istream * ncells;
        CUDA_CHECK(cudaMemcpyAsync(&d_mat[offset], &h_mat[offset],
                                   sizes, cudaMemcpyHostToDevice, streams[istream]));
    }
    for (int istream(0); istream < nstream; ++istream) {
        size_t offset = istream * ncells;
        dim3 blocks(TILEX,TILEY);
        dim3 grids((ncols + TILEX - 1)/TILEX, (nrows + TILEY - 1)/TILEY);
        multByTwo<<<grids, blocks, 0, streams[istream]>>>(nrows, ncols, &d_mat[offset]);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int istream(0); istream < nstream; ++istream) {
        size_t offset = istream * ncells;
        CUDA_CHECK(cudaMemcpyAsync(&h_mat[offset], &d_mat[offset],
                                   sizes, cudaMemcpyDeviceToHost, streams[istream]));
    }

    // Sync host and device
    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();
    end = std::chrono::high_resolution_clock::now();
    std::cout << "With concurrency type 2 compute time (ms): "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
              << std::endl;

    // Clean up
    CUDA_CHECK(cudaFree(d_mat));
    for (int istream(0); istream < nstream; ++istream) {
        CUDA_CHECK(cudaFree(d_mats[istream]));
        CUDA_CHECK(cudaStreamDestroy(streams[istream]));
    }
    CUDA_CHECK(cudaFreeHost(h_mat));

    return 0;
}
