// GPU build of PatchEngine. The engine itself is in patch_engine_impl.h and patch_kernels.h;
// this file only has what is specific to CUDA.

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "patch_kernels.h"

#define CUDA_CHECK(call) CheckCuda((call), __LINE__)

static void CheckCuda(cudaError_t err, int line)
{
	if (err != cudaSuccess)
		throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err) + " at patch_engine_cuda.cu:" + std::to_string(line));
}

template <class F> __global__ void __launch_bounds__(256) RunKernel(F f)
{
	f((int)blockIdx.x, (int)threadIdx.x);
}

template <class F> __global__ void __launch_bounds__(128) RunVfKernel(F f)
{
	__shared__ typename F::Shared sh;
	const int b = (int)blockIdx.x, t = (int)threadIdx.x;
	f.Phase0(sh, b, t);
	__syncthreads();
	f.Phase1(sh, b, t);
	__syncthreads();
	f.Phase2(sh, b, t);
	__syncthreads();
	f.Phase3(sh, b, t);
}

struct Backend
{
	static constexpr int MAX_POOL_BRICKS = 262144;  // 1GB if packed, but see PatchEngine::Impl::Allocate

	cudaStream_t stream = nullptr;
	cudaEvent_t events[2] = { nullptr, nullptr };

	Backend()
	{
		CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
		for (cudaEvent_t &e : events) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
	}
	~Backend()
	{
		for (cudaEvent_t e : events) if (e) cudaEventDestroy(e);
		if (stream) cudaStreamDestroy(stream);
	}

	void *DeviceAlloc(size_t n) { void *p = nullptr; CUDA_CHECK(cudaMalloc(&p, n)); return p; }
	void *HostAlloc(size_t n)   { void *p = nullptr; CUDA_CHECK(cudaMallocHost(&p, n)); return p; }
	void DeviceFree(void *p) { cudaFree(p); }
	void HostFree(void *p)   { cudaFreeHost(p); }
	size_t DeviceBytesFree()
	{
		size_t avail = 0, total = 0;
		CUDA_CHECK(cudaMemGetInfo(&avail, &total));
		return avail;
	}

	void Upload(void *dst, const void *src, size_t n)   { CUDA_CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream)); }
	void Download(void *dst, const void *src, size_t n) { CUDA_CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, stream)); }
	void Fill(void *dst, int byte, size_t n)            { CUDA_CHECK(cudaMemsetAsync(dst, byte, n, stream)); }

	void Mark(int i)
	{
		CUDA_CHECK(cudaEventRecord(events[i], stream));
		// Windows collects commands before passing them to the GPU: this makes it start now
		const cudaError_t e = cudaStreamQuery(stream);
		if (e != cudaErrorNotReady) CUDA_CHECK(e);
	}
	void Wait(int i) { CUDA_CHECK(cudaEventSynchronize(events[i])); }
	void Finish() noexcept { if (stream) cudaStreamSynchronize(stream); }

	template <class F> void Run(int blocks, const F &f)
	{
		RunKernel<F><<<blocks, 256, 0, stream>>>(f);
		CUDA_CHECK(cudaGetLastError());
	}
	template <class F> void RunVf(int blocks, const F &f)
	{
		RunVfKernel<F><<<blocks, 128, 0, stream>>>(f);
		CUDA_CHECK(cudaGetLastError());
	}
};

#include "patch_engine_impl.h"
