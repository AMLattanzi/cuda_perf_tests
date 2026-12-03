#!/bin/bash

nvcc -arch=native -x cu -std=c++17 --expt-extended-lambda matAdd.cpp -o matAdd.exe
