#!/bin/bash

nvcc -arch=sm_120 -x cu -std=c++17 --expt-extended-lambda asyncArena.cpp -o asyncArena.exe -ldl
