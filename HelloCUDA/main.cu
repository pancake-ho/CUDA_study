#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>

__global__ void helloCUDA(void) {
    printf("Hello CUDA from GPU!\n");
}

int main(void) {
    printf("Hello GPU from CPU!\n");

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);

    printf("GPU count: %d\n", count);
    printf("Device status: %s\n", cudaGetErrorString(err));

    if (err != cudaSuccess || count == 0)
        return 1;

    helloCUDA<<<1, 10>>>();

    err = cudaGetLastError();
    printf("Launch status: %s\n", cudaGetErrorString(err));

    err = cudaDeviceSynchronize();
    printf("Sync status: %s\n", cudaGetErrorString(err));

    return err == cudaSuccess ? 0 : 1;
}