# async_arena

The following code measures the cost of allocating and freeing device memory inside a for loop
versus allocating once before the loop. A stripped down version of the AMReX async arena
(`amrex::PArena`, returned by `The_Async_Arena()`) is implemented with `cudaMallocAsync`/`cudaFreeAsync`
on the device's default memory pool, and a small RAII `DeviceArray` class owns each allocation
in the same way an `FArrayBox` built with `The_Async_Arena()` does.

Each iteration adds 1 to a persistent device array through a scratch array and ends with a stream
synchronize (as happens at the end of an `MFIter` loop). The cases are:
1. Scratch allocated once before the loop (async arena).
2. Scratch allocated and freed inside the loop (async arena, pool release threshold set to max so the
   pool keeps its memory, similar to AMReX).
3. Scratch allocated and freed inside the loop (async arena, release threshold 0, the CUDA default,
   so the pool returns memory to the driver at every synchronization).
4. Scratch allocated and freed inside the loop with `cudaMalloc`/`cudaFree`.

The number of iterations defaults to 1000 and may be set on the command line, e.g. `./asyncArena.exe 500`.
Each case is wrapped in an NVTX range, so a timeline may be obtained with
```
nsys profile -t cuda,nvtx -o asyncArena ./asyncArena.exe
```

The following output is obtained on a single A100 GPU on the NERSC Perlmutter machine.
```
TBD
```
