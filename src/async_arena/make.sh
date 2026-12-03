#!/bin/bash

nvcc -arch=native -x cu -std=c++17 --expt-extended-lambda asyncArena.cpp -o asyncArena.exe -ldl
