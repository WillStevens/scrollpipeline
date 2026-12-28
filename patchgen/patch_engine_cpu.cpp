// Single-threaded CPU build of PatchEngine, for testing the engine without a GPU. It runs exactly the
// same kernels, but is very slow compared with the GPU build. Link instead of patch_engine_cuda.obj.
//
// Threads of a GPU kernel can run in any order. Set PATCHGEN_SHUFFLE=1 to run them in a scrambled
// order here: the results must not depend on it.

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "patch_kernels.h"

struct Backend
{
	static constexpr int MAX_POOL_BRICKS = 16384;

	const bool shuffle = getenv("PATCHGEN_SHUFFLE") != NULL;

	void *Alloc(size_t n)
	{
		void *p = malloc(n);
		if (!p) throw std::runtime_error("out of memory");
		memset(p, 0xCD, n);   // like a GPU, don't promise zeros
		return p;
	}
	void *DeviceAlloc(size_t n) { return Alloc(n); }
	void *HostAlloc(size_t n) { return Alloc(n); }
	void DeviceFree(void *p) { free(p); }
	void HostFree(void *p) { free(p); }
	size_t DeviceBytesFree() { return (size_t)1 << 40; }

	void Upload(void *dst, const void *src, size_t n) { memcpy(dst, src, n); }
	void Download(void *dst, const void *src, size_t n) { memcpy(dst, src, n); }
	void Fill(void *dst, int byte, size_t n) { memset(dst, byte, n); }
	void Mark(int) {}
	void Wait(int) {}
	void Finish() {}

	// i-th of n things to do, in normal or scrambled order
	int Order(int i, int n) const
	{
		if (!shuffle) return i;
		const int step = n % 7919 ? 7919 : 7927;   // prime, so every index is visited once
		return (int)(((long long)(n - 1 - i) * step) % n);
	}

	template <class F> void Run(int blocks, const F &f)
	{
		for (int i = 0; i < blocks; i++)
		{
			const int b = Order(i, blocks);
			for (int t = 0; t < pe::TILE_THREADS; t++) f(b, Order(t, pe::TILE_THREADS));
		}
	}
	template <class F> void RunVf(int blocks, const F &f)
	{
		typename F::Shared sh;
		for (int i = 0; i < blocks; i++)
		{
			const int b = Order(i, blocks);
			pe::Miss m;
			if (!f.Get(b, m)) continue;   // only saves time
			const int T = pe::VF_THREADS;
			for (int t = 0; t < T; t++) f.Phase0(sh, b, Order(t, T));
			for (int t = 0; t < T; t++) f.Phase1(sh, b, Order(t, T));
			for (int t = 0; t < T; t++) f.Phase2(sh, b, Order(t, T));
			for (int t = 0; t < T; t++) f.Phase3(sh, b, Order(t, T));
		}
	}
};

#include "patch_engine_impl.h"
