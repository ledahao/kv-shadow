// Compare real index_topk_p batches on identical synthetic queries and keys.
#include "common/check.h"
#include "kernels/prefill_attn.h"

#include <cstdlib>
#include <random>
#include <vector>

template <class T>
T* buffer(size_t n, int fill = 0) {
  T* ptr;
  CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(ptr, fill, n * sizeof(T)));
  return ptr;
}

int main(int argc, char** argv) {
  if (argc != 2) return 3;
  constexpr int rows = 129, stride = 1048576, k = 512, pool_k = 2048;
  const int ctx = std::atoi(argv[1]);
  if (ctx != 32768 && ctx != 131072 && ctx != 1048576) return 3;

  std::mt19937 gen(19);
  std::vector<unsigned char> data((ctx + 64) * 64);
  for (auto& x : data) x = gen();
  auto keys = buffer<uint8_t>(data.size());
  CUDA_CHECK(cudaMemcpy(keys, data.data(), data.size(), cudaMemcpyHostToDevice));
  auto queries = buffer<uint8_t>(rows * 32 * 64);
  CUDA_CHECK(cudaMemcpy(queries, data.data() + 113, rows * 32 * 64, cudaMemcpyHostToDevice));

  std::vector<int> positions(rows);
  for (int i = 0; i < rows; ++i) positions[i] = ctx - rows + i;
  auto pos = buffer<int>(rows);
  CUDA_CHECK(cudaMemcpy(pos, positions.data(), sizeof(int) * rows, cudaMemcpyHostToDevice));
  attn::IndexKeys ik{keys, buffer<uint8_t>((ctx + 64) * 4, 123), ctx + 64};
  attn::IndexQ q{queries, buffer<uint32_t>(rows * 32, 124), buffer<float>(rows * 32, 63)};
  auto top = buffer<int>(rows * k), pool = buffer<int>(rows * pool_k);
  auto tk = buffer<uint16_t>(rows * k), pk = buffer<uint16_t>(rows * pool_k);

  // A tail row exercises the partial final batch in all three configurations.
  std::vector<unsigned char> reference;
  for (int batch : {128, 16, 32, 128}) {
    const size_t count = size_t(batch) * stride;
    auto scratch = buffer<uint16_t>(count * 9 / 8);
    auto call = [&]() {
      dsk::index_topk_p(q, pos, rows, 1, ik, ctx, batch, scratch, stride, k, top, tk,
                        scratch + count, pool_k, pool, pk, 0);
    };
    CUDA_CHECK(cudaMemset(top, 255, rows * k * sizeof(int)));
    CUDA_CHECK(cudaMemset(pool, 255, rows * pool_k * sizeof(int)));
    call();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 3; ++i) call();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));

    std::vector<unsigned char> got;
    auto append = [&](auto ptr, int width) {
      const size_t bytes = size_t(rows) * width * sizeof(*ptr);
      const size_t offset = got.size();
      got.resize(offset + bytes);
      CUDA_CHECK(cudaMemcpy(got.data() + offset, ptr, bytes, cudaMemcpyDeviceToHost));
    };
    append(top, k);
    append(pool, pool_k);
    append(tk, k);
    append(pk, pool_k);
    int first;
    CUDA_CHECK(cudaMemcpy(&first, top, sizeof(int), cudaMemcpyDeviceToHost));
    if (reference.empty()) reference = got;
    if (got != reference || first < 0 || first >= ctx) return 2;
    std::printf("ctx=%d batch=%d ms=%.4f equal=1\n", ctx, batch, ms / 3);
    std::fflush(stdout);
    CUDA_CHECK(cudaFree(scratch));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
  }
}
