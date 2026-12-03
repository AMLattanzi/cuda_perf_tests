#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#define GPU_DEVICE __device__
#define GPU_GLOBAL __global__

#define NTHREAD 1024 // warp size 32 x 32

#define CUDA_CHECK(call)                                                \
do {                                                                    \
    cudaError_t err = (call);                                           \
    if (err != cudaSuccess) {                                           \
        std::fprintf(stderr, "CUDA error '%s' at %s:%d\n",              \
                     cudaGetErrorString(err), __FILE__, __LINE__);      \
        std::exit(EXIT_FAILURE);                                        \
    }                                                                   \
 } while (0)


// Minimal arena interface (mirrors amrex::Arena)
class Arena
{
public:
    virtual ~Arena () = default;
    virtual void* alloc (std::size_t nbytes) = 0;
    virtual void  free  (void* ptr) = 0;
};


// Plain cudaMalloc/cudaFree (cudaFree implicitly synchronizes the device)
class SyncArena : public Arena
{
public:
    void* alloc (std::size_t nbytes) override
    {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, nbytes));
        return ptr;
    }

    void free (void* ptr) override
    {
        CUDA_CHECK(cudaFree(ptr));
    }
};


// Stripped down amrex::PArena (what The_Async_Arena() returns on CUDA).
// Allocations are stream ordered from the device's default memory pool.
// The release threshold controls how much memory the pool keeps reserved
// at a synchronization point instead of returning it to the driver
// (CUDA default is 0; AMReX raises it via amrex.the_async_arena_release_threshold).
class AsyncArena : public Arena
{
public:
    AsyncArena (cudaStream_t stream,
                std::uint64_t release_threshold)
        : m_stream(stream)
    {
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetDefaultMemPool(&m_pool, device));
        CUDA_CHECK(cudaMemPoolGetAttribute(m_pool, cudaMemPoolAttrReleaseThreshold, &m_old_threshold));
        CUDA_CHECK(cudaMemPoolSetAttribute(m_pool, cudaMemPoolAttrReleaseThreshold, &release_threshold));
    }

    ~AsyncArena () override
    {
        // Restore the pool and hand everything back so the next test starts cold
        cudaStreamSynchronize(m_stream);
        cudaMemPoolSetAttribute(m_pool, cudaMemPoolAttrReleaseThreshold, &m_old_threshold);
        cudaMemPoolTrimTo(m_pool, 0);
    }

    void* alloc (std::size_t nbytes) override
    {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMallocAsync(&ptr, nbytes, m_stream));
        return ptr;
    }

    void free (void* ptr) override
    {
        CUDA_CHECK(cudaFreeAsync(ptr, m_stream));
    }

private:
    cudaStream_t  m_stream;
    cudaMemPool_t m_pool;
    std::uint64_t m_old_threshold{0};
};


// RAII owner of device memory from an arena (the role BaseFab/FArrayBox
// plays when constructed with The_Async_Arena()). Freed when out of scope.
template <typename T>
class DeviceArray
{
public:
    DeviceArray (std::size_t n,
                 Arena* arena)
        : m_arena(arena),
          m_ptr(static_cast<T*>(arena->alloc(n * sizeof(T))))
    {}

    ~DeviceArray () { m_arena->free(m_ptr); }

    DeviceArray (const DeviceArray&) = delete;
    DeviceArray& operator= (const DeviceArray&) = delete;

    T* data () const { return m_ptr; }

private:
    Arena* m_arena;
    T*     m_ptr;
};


// parallelForKernel
template <typename F>
GPU_GLOBAL
void
parallelForKernel (int n, F f)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n) {
        f(idx);
    }
}


// Wrapper for parallelForKernel
template <typename F>
void
parallelFor (cudaStream_t stream,
             int n,
             F f)
{
    dim3 block(NTHREAD);
    dim3 grid((n + block.x - 1)/block.x);
    parallelForKernel<<<grid, block, 0, stream>>>(n, f);
}


// Add 1 to the persistent data through the scratch array
void
addOne (cudaStream_t stream,
        int n,
        double* data,
        double* tmp)
{
    parallelFor(stream, n, [=] GPU_DEVICE (int idx)
    {
        tmp[idx]  = data[idx] + 1.0;
        data[idx] = tmp[idx];
    });
}


// Time niter calls of body. Each iteration ends with a stream sync, as
// happens at the end of an amrex::MFIter loop, so pool trimming is exercised.
template <typename F>
void
timeLoop (const char* label,
          cudaStream_t stream,
          int niter,
          F&& body)
{
    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePushA(label);
    auto start = std::chrono::high_resolution_clock::now();
    for (int iter(0); iter < niter; ++iter) {
        body();
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    auto end = std::chrono::high_resolution_clock::now();
    nvtxRangePop();

    auto total = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << label << " time (us): " << total
              << " (" << static_cast<double>(total) / niter << " per iter)"
              << std::endl;
}


// Reset data to 0
void
resetData (cudaStream_t stream,
           int n,
           double* d_data)
{
    CUDA_CHECK(cudaMemsetAsync(d_data, 0, n * sizeof(double), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}


// Confirm every entry was incremented niter times
void
verifyData (cudaStream_t stream,
            int n,
            int niter,
            double* d_data)
{
    std::vector<double> h_data(n);
    CUDA_CHECK(cudaMemcpyAsync(h_data.data(), d_data, n * sizeof(double),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int idx(0); idx < n; ++idx) {
        if (h_data[idx] != static_cast<double>(niter)) {
            std::cout << "  FAILED: data[" << idx << "] = " << h_data[idx]
                      << " expected " << niter << std::endl;
            return;
        }
    }
}


// Main routine
int
main (int argc, char* argv[])
{
    // Sizes
    int n     = 1<<21;
    int niter = (argc > 1) ? std::atoi(argv[1]) : 1000;

    std::cout << "Number of cells: " << n << std::endl;
    std::cout << "Number of threads: " << NTHREAD << std::endl;
    std::cout << "Number of blocks: " << (n + NTHREAD - 1) / NTHREAD << std::endl;

    // Stream ordered allocation support
    int device, poolSupport;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&poolSupport, cudaDevAttrMemoryPoolsSupported, device));
    if (!poolSupport) {
        std::cout << "Device does not support cudaMallocAsync" << std::endl;
        return 1;
    }

    std::cout << "Array size (MB): " << n * sizeof(double) / (1<<20)
              << ", iterations: " << niter << std::endl;

    // Non-blocking stream (AMReX's Gpu::gpuStream())
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Persistent data that is incremented every iteration
    double* d_data;
    CUDA_CHECK(cudaMalloc((void**) &d_data, n * sizeof(double)));

    // Warm up the kernel launch
    {
        SyncArena arena;
        DeviceArray<double> tmp(n, &arena);
        addOne(stream, n, d_data, tmp.data());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    const std::uint64_t keepAll = std::numeric_limits<std::uint64_t>::max();

    // ASYNC ARENA: allocate before vs inside the loop (pool keeps memory)
    //==============================================================
    {
        AsyncArena arena(stream, keepAll);

        resetData(stream, n, d_data);
        {
            DeviceArray<double> tmp(n, &arena);
            timeLoop("Alloc before loop (async arena)       ", stream, niter, [&] ()
            {
                addOne(stream, n, d_data, tmp.data());
            });
        }
        verifyData(stream, n, niter, d_data);

        resetData(stream, n, d_data);
        timeLoop("Alloc inside loop (async arena)       ", stream, niter, [&] ()
        {
            DeviceArray<double> tmp(n, &arena);
            addOne(stream, n, d_data, tmp.data());
        });
        verifyData(stream, n, niter, d_data);
    }

    // ASYNC ARENA: release threshold 0 (CUDA default), pool is trimmed at every sync
    //==============================================================
    {
        AsyncArena arena(stream, 0);

        resetData(stream, n, d_data);
        timeLoop("Alloc inside loop (async, threshold 0)", stream, niter, [&] ()
        {
            DeviceArray<double> tmp(n, &arena);
            addOne(stream, n, d_data, tmp.data());
        });
        verifyData(stream, n, niter, d_data);
    }

    // SYNC ARENA: cudaMalloc/cudaFree outside the loop
    //==============================================================
    {
        SyncArena arena;

        resetData(stream, n, d_data);
        {
            DeviceArray<double> tmp(n, &arena);
            timeLoop("Alloc outside loop (cudaMalloc/Free)   ", stream, niter, [&] ()
            {
                addOne(stream, n, d_data, tmp.data());
            });
        }
        verifyData(stream, n, niter, d_data);
    }

    // SYNC ARENA: cudaMalloc/cudaFree inside the loop
    //==============================================================
    {
        SyncArena arena;

        resetData(stream, n, d_data);
        timeLoop("Alloc inside loop (cudaMalloc/Free)   ", stream, niter, [&] ()
        {
            DeviceArray<double> tmp(n, &arena);
            addOne(stream, n, d_data, tmp.data());
        });
        verifyData(stream, n, niter, d_data);
    }

    // Clean up
    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaStreamDestroy(stream));

    return 0;
}
