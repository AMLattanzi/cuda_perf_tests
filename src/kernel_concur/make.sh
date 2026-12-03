#!/bin/bash

# -arch=native targets the GPU on this machine (use e.g. -arch=sm_80 for A100)
nvcc -arch=native -lineinfo -x cu -std=c++17 --expt-extended-lambda kernelConcur.cpp -o kernelConcur.exe
