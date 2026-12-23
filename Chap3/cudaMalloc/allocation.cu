#include <stdio.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

int main(void)
{
    int *dDataPtr;

    cudaError_t err = cudaMalloc(&dDataPtr, sizeof(int)*32);

    if (err != cudaSuccess) {
        printf("Allocation failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    
    printf("Allocation Successful!\n");
    printf("GPU Address: %p\n", (void*)dDataPtr);

    cudaFree(dDataPtr);

    return 0;
}