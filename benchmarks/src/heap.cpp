// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0

// Loaded only in untimed replay processes. Count successful requests on
// the calling thread without allocating storage from inside the hooks.
#include <cstdlib>
#include <cstddef>

namespace {
thread_local size_t* active = nullptr;
void record(void* pointer, size_t bytes) {
  if (active && pointer) {
    ++active[0];
    active[1] += bytes;
  }
}
} // namespace

/// Activate two caller-owned counters, or pass null to stop the probe.
extern "C" void convex_heap_probe(size_t* counters) { active = counters; }

#ifdef __APPLE__
#define ORIGINAL(name) name
#define INTERPOSE(name)                                                        \
  __attribute__((used, section("__DATA,__interpose"))) static const struct {   \
    decltype(&wrap_##name) replacement;                                        \
    decltype(&name) original;                                                  \
  } hook_##name = {wrap_##name, name}
#elif defined(__GLIBC__)
// glibc entry points avoid recursive dlsym calls during loader startup.
#define ORIGINAL(name) __libc_##name
#define INTERPOSE(name)                                                        \
  extern "C" decltype(wrap_##name) name __attribute__((alias("wrap_" #name)))
extern "C" {
decltype(malloc) __libc_malloc;
decltype(calloc) __libc_calloc;
decltype(realloc) __libc_realloc;
}
#else
#error Heap replay requires macOS or glibc
#endif

extern "C" void* wrap_malloc(size_t bytes) noexcept {
  void* p = ORIGINAL(malloc)(bytes);
  record(p, bytes);
  return p;
}
INTERPOSE(malloc);

extern "C" void* wrap_calloc(size_t count, size_t bytes) noexcept {
  void* p = ORIGINAL(calloc)(count, bytes);
  record(p, count * bytes);
  return p;
}
INTERPOSE(calloc);

extern "C" void* wrap_realloc(void* old, size_t bytes) noexcept {
  void* p = ORIGINAL(realloc)(old, bytes);
  record(p, bytes);
  return p;
}
INTERPOSE(realloc);
