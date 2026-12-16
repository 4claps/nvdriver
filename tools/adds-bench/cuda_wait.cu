// SPDX-License-Identifier: MIT
// Standalone CUDA producer/consumer baseline. No driver changes.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <vector>

#define CUDA(x)                                                                \
  do {                                                                         \
    cudaError_t cuda_status_ = (x);                                            \
    if (cuda_status_ != cudaSuccess)                                           \
      throw std::runtime_error(std::string(#x) + ": " +                        \
                               cudaGetErrorString(cuda_status_));              \
  } while (0)
using Clock = std::chrono::steady_clock;
static double ns(Clock::duration d) {
  return std::chrono::duration<double, std::nano>(d).count();
}
static long long cpu_ns() {
  timespec t{};
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t))
    throw std::runtime_error("cpu clock");
  return 1000000000LL * t.tv_sec + t.tv_nsec;
}
__global__ void produce(unsigned *p, unsigned v) { *p = v; }
__global__ void consume(const unsigned *p, unsigned *out, unsigned i) {
  out[i] = *p;
}
static int parse(const char *s, int lo, int hi) {
  char *end = nullptr;
  long n = strtol(s, &end, 10);
  if (!*s || *end || n < lo || n > hi)
    throw std::runtime_error("invalid numeric argument");
  return int(n);
}
int main(int argc, char **argv) try {
  if (argc != 5)
    throw std::runtime_error(
        "usage: cuda_wait stream|event 1|8|64|512 idle|sparse|dense samples");
  std::string mode = argv[1], pattern = argv[3];
  int n = parse(argv[2], 1, 512), rounds = parse(argv[4], 1, 10000);
  if ((n != 1 && n != 8 && n != 64 && n != 512) ||
      (mode != "stream" && mode != "event") ||
      (pattern != "idle" && pattern != "sparse" && pattern != "dense"))
    throw std::runtime_error("invalid case");
  int device = 0, driver = 0, runtime = 0;
  CUDA(cudaGetDevice(&device));
  CUDA(cudaDriverGetVersion(&driver));
  CUDA(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp props{};
  CUDA(cudaGetDeviceProperties(&props, device));
  char pci[32]{};
  CUDA(cudaDeviceGetPCIBusId(pci, sizeof(pci), device));
  fprintf(stderr, "pci_bdf=%s\n", pci);
  fprintf(
      stderr,
      "device=%s driver_api=%d runtime_api=%d mode=%s waiters=%d pattern=%s\n",
      props.name, driver, runtime, mode.c_str(), n, pattern.c_str());
  unsigned *source = nullptr, *output = nullptr;
  CUDA(cudaMalloc(&source, sizeof(unsigned)));
  CUDA(cudaMalloc(&output, n * sizeof(unsigned)));
  std::vector<unsigned> check(n);
  cudaStream_t producer{};
  CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
  cudaEvent_t ready{};
  CUDA(cudaEventCreate(&ready));
  std::vector<cudaStream_t> streams(n);
  std::vector<cudaEvent_t> done(n);
  for (int i = 0; i < n; ++i) {
    CUDA(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&done[i]));
  }
  // Use one warmup per case; exclude setup and validation copies from measured
  // region.
  printf("sample,waiter,host_batch_ns,process_cpu_ns,voluntary_context_"
         "switches,producer_end_to_consumer_end_ns,correct\n");
  for (int r = -1; r < rounds; ++r) {
    const unsigned value = 0x9e3779b9u ^ unsigned(r + 2);
    // Poison output so a missing consumer cannot pass with stale data.
    CUDA(cudaMemset(output, 0, n * sizeof(unsigned)));
    CUDA(cudaDeviceSynchronize());
    // Complete all benchmark setup work before the quiet interval.
    if (pattern == "idle")
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (pattern == "sparse")
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    rusage a{}, b{};
    if (getrusage(RUSAGE_SELF, &a))
      throw std::runtime_error("rusage");
    auto start = Clock::now();
    auto cpu = cpu_ns();
    produce<<<1, 1, 0, producer>>>(source, value);
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(ready, producer));
    if (mode == "event")
      CUDA(cudaEventSynchronize(
          ready)); // host-gated dispatch, not N host threads
    for (int i = 0; i < n; ++i) {
      if (mode == "stream")
        CUDA(cudaStreamWaitEvent(streams[i], ready, 0));
      consume<<<1, 1, 0, streams[i]>>>(source, output, i);
      CUDA(cudaGetLastError());
      CUDA(cudaEventRecord(done[i], streams[i]));
    }
    for (auto e : done)
      CUDA(cudaEventSynchronize(e));
    auto end = Clock::now();
    auto used = cpu_ns() - cpu;
    if (getrusage(RUSAGE_SELF, &b))
      throw std::runtime_error("rusage");
    CUDA(cudaMemcpy(check.data(), output, n * sizeof(unsigned),
                    cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      if (check[i] != value)
        throw std::runtime_error("incorrect consumer output");
      float ms = 0;
      CUDA(cudaEventElapsedTime(&ms, ready, done[i]));
      if (r >= 0)
        printf("%d,%d,%.0f,%lld,%ld,%.3f,1\n", r, i, ns(end - start), used,
               b.ru_nvcsw - a.ru_nvcsw, double(ms) * 1000000.);
    }
    if (fflush(stdout) == EOF)
      throw std::runtime_error("CSV flush failed");
  }
  for (int i = 0; i < n; ++i) {
    CUDA(cudaEventDestroy(done[i]));
    CUDA(cudaStreamDestroy(streams[i]));
  }
  CUDA(cudaEventDestroy(ready));
  CUDA(cudaStreamDestroy(producer));
  CUDA(cudaFree(output));
  CUDA(cudaFree(source));
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
