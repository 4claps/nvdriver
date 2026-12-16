/* Minimal OpenCL 3.0 probe: vector-add on whatever device the ICD exposes.
 * Verifies the compute path actually executes, not merely enumerates. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *src =
  "__kernel void vadd(__global const float *a, __global const float *b,\n"
  "                    __global float *c, const uint n) {\n"
  "  uint i = get_global_id(0);\n"
  "  if (i < n) c[i] = a[i] + b[i];\n"
  "}\n";

#define N 1024

int main(void) {
  cl_platform_id plats[16]; cl_device_id dev; cl_int err;
  cl_uint np = 0, nd = 0;

  err = clGetPlatformIDs(16, plats, &np);
  if (err != CL_SUCCESS || np == 0) { printf("FAIL clGetPlatformIDs err=%d\n", err); return 1; }
  printf("platforms=%u\n", np);

  for (cl_uint p = 0; p < np; p++) {
    cl_platform_id plat = plats[p];
    char pname[256] = {0};
    clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof pname, pname, NULL);
    err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, &nd);
    if (err != CL_SUCCESS || nd == 0) { printf("platform %u (%s): no device (err=%d)\n", p, pname, err); continue; }

    char name[256] = {0};
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL);
    size_t cu = 0;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    if (err != CL_SUCCESS) { printf("  %s: clCreateContext err=%d\n", name, err); continue; }
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err);
    if (err != CL_SUCCESS) { printf("  %s: queue err=%d\n", name, err); clReleaseContext(ctx); continue; }
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    err = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
      char log[4096] = {0};
      clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
      printf("  %s: build err=%d log=%s\n", name, err, log);
      clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx); continue;
    }
    cl_kernel k = clCreateKernel(prog, "vadd", &err);
    float *ha = malloc(N * sizeof(float)), *hb = malloc(N * sizeof(float)), *hc = malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) { ha[i] = (float)i; hb[i] = (float)(i * 2); hc[i] = -1.0f; }
    cl_mem ba = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * sizeof(float), ha, &err);
    cl_mem bb = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * sizeof(float), hb, &err);
    cl_mem bc = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, N * sizeof(float), NULL, &err);
    clSetKernelArg(k, 0, sizeof(cl_mem), &ba);
    clSetKernelArg(k, 1, sizeof(cl_mem), &bb);
    clSetKernelArg(k, 2, sizeof(cl_mem), &bc);
    cl_uint n = N;
    clSetKernelArg(k, 3, sizeof(cl_uint), &n);
    size_t gws = N;
    err = clEnqueueNDRangeKernel(q, k, 1, NULL, &gws, NULL, 0, NULL, NULL);
    if (err != CL_SUCCESS) { printf("  %s: enqueue err=%d\n", name, err); goto cleanup; }
    err = clEnqueueReadBuffer(q, bc, CL_TRUE, 0, N * sizeof(float), hc, 0, NULL, NULL);
    if (err != CL_SUCCESS) { printf("  %s: read err=%d\n", name, err); goto cleanup; }

    double sum = 0;
    for (int i = 0; i < N; i++) sum += hc[i];
    double expect = 0;
    for (int i = 0; i < N; i++) expect += (double)i * 3.0;
    int ok = (sum == expect);
    printf("  [%s] %s: CUs=%zu vector-add sum=%.1f expect=%.1f -> %s\n", pname, name, cu, sum, expect, ok ? "PASS" : "FAIL");
cleanup:
    clReleaseMemObject(ba); clReleaseMemObject(bb); clReleaseMemObject(bc);
    clReleaseKernel(k); clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
    free(ha); free(hb); free(hc);
    if (!ok) return 1;
  }
  printf("ALL OK\n");
  return 0;
}
