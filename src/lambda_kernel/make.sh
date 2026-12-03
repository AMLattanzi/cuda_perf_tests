#!/bin/bash

nvcc -arch=native -x cu -std=c++17 --expt-extended-lambda lambdaKernel.cpp -o lambdaKernel.exe
