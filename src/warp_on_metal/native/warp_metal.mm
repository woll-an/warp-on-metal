// The Metal runtime of Warp's Metal device: Warp's CPU device whose kernels run on the GPU (Apple silicon's memory
// is unified). The CPU device's memory is one shared buffer, the arena: a host pointer into it is a GPU address
// wm_arena_delta() further, which the kernels add to their arrays' pointers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

id<MTLDevice> device;
id<MTLCommandQueue> queue;
id<MTLBuffer> arena, scratch, args_ring;
size_t arena_size, scratch_size, ring_size, ring_used = 0;
// The iterations of a loop, per entry, past which it stops and traps (wp_loop of metal_crt.h).
uint32_t loop_limit = 1u << 16;
id<MTLCommandBuffer> batch;
id<MTLComputeCommandEncoder> encoder;
id<MTLComputePipelineState> reset_pipeline, copy_pipeline, copy16_pipeline, fill_pipeline, scan_int_pipeline;
// The threads of the scan's one threadgroup.
constexpr int kScanThreads = 1024;
int batched = 0;
double last_gpu_seconds = 0;
std::string last_error;
std::mutex mutex;

// Best-fit sub-allocator over the arena: free blocks by offset (to merge neighbors) and by size (to fit).
constexpr size_t kAlign = 256;
std::map<size_t, size_t> free_by_offset;
std::multimap<size_t, size_t> free_by_size;
std::map<size_t, size_t> used;  // offset -> size
size_t bytes_used = 0;

void add_free(size_t off, size_t size) {
    free_by_offset[off] = size;
    free_by_size.emplace(size, off);
}
void remove_free(size_t off, size_t size) {
    free_by_offset.erase(off);
    auto range = free_by_size.equal_range(size);
    for (auto it = range.first; it != range.second; ++it)
        if (it->second == off) {
            free_by_size.erase(it);
            return;
        }
}

void begin_encoder() {
    if (encoder) return;
    batch = [queue commandBuffer];
    encoder = [batch computeCommandEncoder];  // serial: each dispatch sees the previous ones' writes
    [encoder useResource:arena usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [encoder useResource:scratch usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [encoder useResource:args_ring usage:MTLResourceUsageRead];
}

}  // namespace

extern "C" {

const char* wm_last_error() { return last_error.c_str(); }

int wm_init(size_t arena_bytes, size_t scratch_bytes, size_t ring_bytes) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            last_error = "no Metal device";
            return 1;
        }
        queue = [device newCommandQueue];
        arena_size = arena_bytes;
        scratch_size = scratch_bytes;
        ring_size = ring_bytes;
        // Shared storage, committed lazily by the OS as pages are touched.
        arena = [device newBufferWithLength:arena_size options:MTLResourceStorageModeShared];
        scratch = [device newBufferWithLength:scratch_size + 4096 options:MTLResourceStorageModeShared];
        args_ring = [device newBufferWithLength:ring_size options:MTLResourceStorageModeShared];
        if (!arena || !scratch || !args_ring) {
            last_error = "could not allocate the arena";
            return 1;
        }
        add_free(0, arena_size);
        // A one-thread kernel that resets the tiles' scratch counter before a launch that uses it.
        NSString* src = @"#include <metal_stdlib>\n"
                         "kernel void wm_reset(device uint* counter [[buffer(0)]]) {\n"
                         "    counter[2] = metal::max(counter[2], counter[0]);  // the peak of the launches before\n"
                         "    counter[0] = 0;\n"
                         "}\n"
                         // Copies within the arena, by their offsets: bytes, or 16 at a time when all are aligned.
                         "struct wm_copy_args { ulong dst, src, n; };\n"
                         "kernel void wm_copy(device uchar* arena [[buffer(0)]], constant wm_copy_args& a [[buffer(1)]],\n"
                         "                    uint i [[thread_position_in_grid]]) {\n"
                         "    if (i < a.n) arena[a.dst + i] = arena[a.src + i];\n"
                         "}\n"
                         "kernel void wm_copy16(device uint4* arena [[buffer(0)]], constant wm_copy_args& a [[buffer(1)]],\n"
                         "                      uint i [[thread_position_in_grid]]) {\n"
                         "    if (i < a.n / 16) arena[a.dst / 16 + i] = arena[a.src / 16 + i];\n"
                         "}\n"
                         // Fills bytes within the arena with a value's bytes, repeated.
                         "struct wm_fill_args { ulong dst, n, size; uchar value[64]; };\n"
                         "kernel void wm_fill(device uchar* arena [[buffer(0)]], constant wm_fill_args& a [[buffer(1)]],\n"
                         "                    uint i [[thread_position_in_grid]]) {\n"
                         "    if (i < a.n) arena[a.dst + i] = a.value[i % a.size];\n"
                         "}\n"
                         // A prefix sum of 32-bit integers within the arena, by one threadgroup: each thread sums its
                         // run of the values, the threadgroup scans the sums, and each thread writes its run's prefix.
                         "struct wm_scan_args { ulong in, out, n; uint inclusive; };\n"
                         "kernel void wm_scan_int(device int* arena [[buffer(0)]], constant wm_scan_args& a [[buffer(1)]],\n"
                         "                        uint t [[thread_position_in_threadgroup]],\n"
                         "                        uint T [[threads_per_threadgroup]]) {\n"
                         "    threadgroup int sums[1024];\n"
                         "    ulong per = (a.n + T - 1) / T, lo = metal::min(a.n, t * per), hi = metal::min(a.n, lo + per);\n"
                         "    device int* in = arena + a.in / 4;\n"
                         "    device int* out = arena + a.out / 4;\n"
                         "    int run = 0;\n"
                         "    for (ulong i = lo; i < hi; ++i) run += in[i];\n"
                         "    sums[t] = run;\n"
                         "    threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n"
                         "    for (uint off = 1; off < T; off <<= 1) {\n"
                         "        int v = t >= off ? sums[t - off] : 0;\n"
                         "        threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n"
                         "        sums[t] += v;\n"
                         "        threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n"
                         "    }\n"
                         "    int prefix = sums[t] - run;\n"
                         "    for (ulong i = lo; i < hi; ++i) {\n"
                         "        int x = in[i];\n"
                         "        prefix += x;\n"
                         "        out[i] = a.inclusive ? prefix : prefix - x;\n"
                         "    }\n"
                         "}\n";
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            last_error = err ? err.localizedDescription.UTF8String : "the reset kernel didn't compile";
            return 1;
        }
        reset_pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wm_reset"] error:&err];
        copy_pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wm_copy"] error:&err];
        copy16_pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wm_copy16"]
                                                                error:&err];
        fill_pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wm_fill"] error:&err];
        scan_int_pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wm_scan_int"]
                                                                  error:&err];
        if (!reset_pipeline || !copy_pipeline || !copy16_pipeline || !fill_pipeline || !scan_int_pipeline ||
            scan_int_pipeline.maxTotalThreadsPerThreadgroup < kScanThreads) {
            last_error = err ? err.localizedDescription.UTF8String : "the runtime's kernels' pipelines failed";
            return 1;
        }
        return 0;
    }
}

void* wm_arena_base() { return arena.contents; }
size_t wm_arena_size() { return arena_size; }
int64_t wm_arena_delta() { return (int64_t)arena.gpuAddress - (int64_t)(uintptr_t)arena.contents; }
uint64_t wm_scratch_gpu() { return scratch.gpuAddress; }
size_t wm_scratch_capacity() { return scratch_size; }
size_t wm_bytes_used() { return bytes_used; }

void* wm_alloc(size_t size) {
    std::lock_guard<std::mutex> lock(mutex);
    size = (size + kAlign - 1) / kAlign * kAlign;
    if (size == 0) size = kAlign;
    auto it = free_by_size.lower_bound(size);
    if (it == free_by_size.end()) return nullptr;
    size_t off = it->second, block = it->first;
    remove_free(off, block);
    if (block > size) add_free(off + size, block - size);
    used[off] = size;
    bytes_used += size;
    return (char*)arena.contents + off;
}

void wm_free(void* ptr) {
    std::lock_guard<std::mutex> lock(mutex);
    size_t off = (char*)ptr - (char*)arena.contents;
    auto u = used.find(off);
    if (u == used.end()) return;
    size_t size = u->second;
    used.erase(u);
    bytes_used -= size;
    // Merge with the free neighbors.
    auto next = free_by_offset.find(off + size);
    if (next != free_by_offset.end()) {
        size_t nsize = next->second;
        remove_free(off + size, nsize);
        size += nsize;
    }
    auto prev = free_by_offset.lower_bound(off);
    if (prev != free_by_offset.begin()) {
        --prev;
        if (prev->first + prev->second == off) {
            size_t poff = prev->first, psize = prev->second;
            remove_free(poff, psize);
            off = poff;
            size += psize;
        }
    }
    add_free(off, size);
}

// A library from Metal source (the runtime compiler, as NVRTC); null on error (see wm_last_error).
void* wm_compile(const char* source) {
    @autoreleasepool {
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_2;
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(source) options:opts error:&err];
        if (!lib) {
            last_error = err ? err.localizedDescription.UTF8String : "compile failed";
            return nullptr;
        }
        return (__bridge_retained void*)lib;
    }
}

// A kernel's pipeline, with the process-wide function constants (the scratch, the arena's delta, the loop limit).
void* wm_pipeline(void* library, const char* name, int* max_threads) {
    @autoreleasepool {
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library;
        MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
        uint64_t base = scratch.gpuAddress;
        uint32_t capacity = (uint32_t)scratch_size;
        int64_t delta = wm_arena_delta();
        [fc setConstantValue:&base type:MTLDataTypeULong atIndex:0];
        [fc setConstantValue:&capacity type:MTLDataTypeUInt atIndex:1];
        [fc setConstantValue:&delta type:MTLDataTypeLong atIndex:2];
        [fc setConstantValue:&loop_limit type:MTLDataTypeUInt atIndex:3];
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:@(name) constantValues:fc error:&err];
        if (!fn) {
            last_error = err ? err.localizedDescription.UTF8String : std::string("no function ") + name;
            return nullptr;
        }
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            last_error = err ? err.localizedDescription.UTF8String : "pipeline failed";
            return nullptr;
        }
        *max_threads = (int)p.maxTotalThreadsPerThreadgroup;
        return (__bridge_retained void*)p;
    }
}

int wm_sync();

}  // extern "C"

namespace {

// A dispatch: a pipeline and its arguments' bytes, bound at buffer 0 (Warp's kernels), or after the arena (the
// runtime's own kernels: copies, fills, scans).
struct Dispatch {
    id<MTLComputePipelineState> pipeline;
    bool arena_first;
    bool uses_scratch;
    size_t threads;
    int group;
    size_t args_offset;  // in the recording's arguments
};

// A recorded step: dispatches, and loops (capture_while's) whose condition is checked on the host.
struct Node {
    bool loop;
    Dispatch dispatch;
    uint64_t condition;  // a loop's: the offset of its int32 condition in the arena
    size_t body_end;     // a loop's: its body is the nodes after it, up to this one
    int ahead;           // a loop's: the iterations it runs before it checks its condition
    int done_at_first;   // a loop's: its replays in a row that had ended by their first check
};

struct Recording {
    std::vector<Node> nodes;
    std::vector<char> args;
    id<MTLBuffer> buffer;  // the arguments, once recorded
};

Recording* recording = nullptr;
int record_paused = 0;
std::vector<size_t> open_loops;

void encode(const Dispatch& d, id<MTLBuffer> args, size_t offset) {
    begin_encoder();
    if (d.uses_scratch) {
        [encoder setComputePipelineState:reset_pipeline];
        [encoder setBuffer:scratch offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [encoder setComputePipelineState:d.pipeline];
    if (d.arena_first) {
        [encoder setBuffer:arena offset:0 atIndex:0];
        [encoder setBuffer:args offset:offset atIndex:1];
    } else {
        [encoder setBuffer:args offset:offset atIndex:0];
    }
    [encoder dispatchThreads:MTLSizeMake(d.threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(d.group, 1, 1)];
    ++batched;
}

// Encodes a dispatch into the open batch, its arguments copied into the ring, and records it if a recording is on.
int dispatch(Dispatch d, const void* args, size_t args_len) {
    size_t need = (args_len + 255) / 256 * 256;
    if (need > ring_size) {
        last_error = "kernel arguments larger than the ring";
        return 1;
    }
    if (ring_used + need > ring_size && wm_sync()) return 1;
    memcpy((char*)args_ring.contents + ring_used, args, args_len);
    encode(d, args_ring, ring_used);
    ring_used += need;
    if (recording && !record_paused) {
        d.args_offset = (recording->args.size() + 255) / 256 * 256;
        recording->args.resize(d.args_offset + args_len);
        memcpy(recording->args.data() + d.args_offset, args, args_len);
        recording->nodes.push_back(Node{false, d, 0, 0, 0});
    }
    return 0;
}

// The threadgroup of the runtime's own kernels.
int runtime_group(id<MTLComputePipelineState> p) {
    return p.maxTotalThreadsPerThreadgroup < 256 ? (int)p.maxTotalThreadsPerThreadgroup : 256;
}

uint64_t arena_offset(const void* ptr) { return (uint64_t)((const char*)ptr - (const char*)arena.contents); }

// A replayed loop that runs this many iterations past the ones it ran ahead hasn't ended: an error.
constexpr int kMaxReplayedIterations = 1 << 16;
// A replayed loop runs one iteration fewer ahead after this many replays in a row that had ended by their first check.
constexpr int kDoneAtFirst = 8;
double total_gpu_seconds = 0.0;
long syncs = 0;

int replay(Recording& r, size_t begin, size_t end) {
    for (size_t i = begin; i < end;) {
        Node& n = r.nodes[i];
        if (!n.loop) {
            encode(n.dispatch, r.buffer, n.dispatch.args_offset);
            ++i;
            continue;
        }
        int iterations = 0;
        for (; iterations < n.ahead; ++iterations)
            if (replay(r, i + 1, n.body_end)) return 1;
        int more = 0;
        for (;; ++more) {
            if (wm_sync()) return 1;
            if (*(int32_t*)((char*)arena.contents + n.condition) == 0) break;
            if (more == kMaxReplayedIterations) {
                last_error = "a replayed loop didn't end";
                return 1;
            }
            if (replay(r, i + 1, n.body_end)) return 1;
            ++iterations;
        }
        // Each check waits for the GPU (about 0.2 ms idle): run ahead as many iterations as this time, so that a loop
        // whose count holds checks once. Its body does nothing once the condition is false (the backend's
        // _RUN_AHEAD_BODIES), but each iteration costs its launches: after kDoneAtFirst replays in a row that had
        // ended by their first check, one fewer.
        if (more > 0) {
            n.ahead = iterations;
            n.done_at_first = 0;
        } else if (++n.done_at_first >= kDoneAtFirst) {
            n.ahead = n.ahead > 0 ? n.ahead - 1 : 0;
            n.done_at_first = 0;
        }
        i = n.body_end;
    }
    return 0;
}

}  // namespace

extern "C" {

// Encodes a launch of `threads` threads into the open batch; the arguments are copied.
int wm_launch(void* pipeline, const void* args, size_t args_len, size_t threads, int threadgroup, int uses_scratch) {
    @autoreleasepool {
        Dispatch d{(__bridge id<MTLComputePipelineState>)pipeline, false, uses_scratch != 0, threads, threadgroup, 0};
        return dispatch(d, args, args_len);
    }
}

// Encodes a copy of `n` bytes within the arena (host pointers into it) into the open batch, as a launch.
int wm_copy(void* dst, const void* src, size_t n) {
    @autoreleasepool {
        if (n == 0) return 0;
        struct {
            uint64_t dst, src, n;
        } args = {arena_offset(dst), arena_offset(src), n};
        bool wide = (args.dst | args.src | args.n) % 16 == 0;
        id<MTLComputePipelineState> p = wide ? copy16_pipeline : copy_pipeline;
        return dispatch(Dispatch{p, true, false, wide ? n / 16 : n, runtime_group(p), 0}, &args, sizeof(args));
    }
}

// Encodes a fill of `n` bytes within the arena with a value of `size` bytes (at most 64), repeated.
int wm_fill(void* dst, const void* value, size_t size, size_t n) {
    @autoreleasepool {
        if (n == 0) return 0;
        if (size == 0 || size > 64) {
            last_error = "a fill's value is larger than 64 bytes";
            return 1;
        }
        struct {
            uint64_t dst, n, size;
            uint8_t value[64];
        } args = {arena_offset(dst), n, size, {}};
        memcpy(args.value, value, size);
        return dispatch(Dispatch{fill_pipeline, true, false, n, runtime_group(fill_pipeline), 0}, &args, sizeof(args));
    }
}

// Encodes a prefix sum of `n` 32-bit integers within the arena (host pointers into it; `in` may be `out`).
int wm_scan_int(const void* in, void* out, size_t n, int inclusive) {
    @autoreleasepool {
        if (n == 0) return 0;
        struct {
            uint64_t in, out, n;
            uint32_t inclusive;
        } args = {arena_offset(in), arena_offset(out), n, (uint32_t)(inclusive != 0)};
        return dispatch(Dispatch{scan_int_pipeline, true, false, kScanThreads, kScanThreads, 0}, &args, sizeof(args));
    }
}

// Starts recording the dispatches encoded from now on (see wm_replay); nonzero if a recording is on.
int wm_record_begin() {
    if (recording) {
        last_error = "a recording is on";
        return 1;
    }
    recording = new Recording();
    record_paused = 0;
    open_loops.clear();
    return 0;
}

// Pauses (1) or resumes (0) the recording: e.g. for a loop's iterations after the one recorded.
void wm_record_pause(int paused) { record_paused += paused ? 1 : -1; }

// Records a loop whose body is the dispatches recorded until wm_record_loop_end, run while the int32 at `condition`
// (in the arena) isn't zero.
void wm_record_loop_begin(const void* condition) {
    if (!recording || record_paused) return;
    open_loops.push_back(recording->nodes.size());
    recording->nodes.push_back(Node{true, Dispatch{}, arena_offset(condition), 0, 0, 0});
}

// Ends the loop recorded last, which runs `ahead` iterations before it checks its condition.
void wm_record_loop_end(int ahead) {
    if (!recording || record_paused || open_loops.empty()) return;
    Node& n = recording->nodes[open_loops.back()];
    open_loops.pop_back();
    n.body_end = recording->nodes.size();
    n.ahead = ahead;
}

// Ends the recording: a handle for wm_replay and wm_record_free, or null on an error (an open loop).
void* wm_record_end() {
    @autoreleasepool {
        Recording* r = recording;
        recording = nullptr;
        if (!r) return nullptr;
        if (!open_loops.empty()) {
            last_error = "a recording ended in a loop";
            delete r;
            return nullptr;
        }
        r->buffer = [device newBufferWithBytes:r->args.empty() ? "" : r->args.data()
                                        length:r->args.empty() ? 16 : r->args.size()
                                       options:MTLResourceStorageModeShared];
        return r;
    }
}

// The dispatches a recording replays.
size_t wm_record_size(void* handle) { return ((Recording*)handle)->nodes.size(); }

void wm_record_free(void* handle) {
    @autoreleasepool {
        delete (Recording*)handle;
    }
}

// Encodes a recording's dispatches into the open batch, waiting for the GPU at its loops' checks; nonzero on an error.
int wm_replay(void* handle) {
    @autoreleasepool {
        Recording* r = (Recording*)handle;
        return replay(*r, 0, r->nodes.size());
    }
}

int wm_pending() { return batched; }
// The GPU's busy time summed over the batches, and the batches waited for (the host's syncs), since the start.
double wm_total_gpu_seconds() { return total_gpu_seconds; }
long wm_syncs() { return syncs; }
double wm_last_gpu_seconds() { return last_gpu_seconds; }

// Commits the batch and waits for it; nonzero on a GPU error (see wm_last_error).
int wm_sync() {
    @autoreleasepool {
        if (!encoder) return 0;
        [encoder endEncoding];
        // A kernel that never ends (macOS doesn't time out compute work) hangs the GPU and starves the machine: past
        // the timeout, the process exits, which stops it.
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [batch addCompletedHandler:^(id<MTLCommandBuffer>) {
          dispatch_semaphore_signal(done);
        }];
        [batch commit];
        const char* limit = getenv("WARP_METAL_GPU_TIMEOUT_S");
        double seconds = limit ? atof(limit) : 10.0;
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(seconds * 1e9)))) {
            fprintf(stderr, "[warp_on_metal] a GPU batch of %d launches ran over %.0f s: exiting, to stop it\n", batched,
                    seconds);
            fflush(stderr);
            _exit(70);
        }
        int failed = batch.error != nil;
        last_gpu_seconds = batch.GPUEndTime - batch.GPUStartTime;
        total_gpu_seconds += last_gpu_seconds;
        ++syncs;
        if (failed) last_error = batch.error.localizedDescription.UTF8String;
        encoder = nil;
        batch = nil;
        ring_used = 0;
        batched = 0;
        return failed;
    }
}

// The scratch the last launches took (bytes): beyond the capacity, tiles overflowed.
uint32_t wm_scratch_used() { return *(uint32_t*)scratch.contents; }

// The most scratch a launch took since the last call (bytes): beyond the capacity, tiles overflowed. Reset.
uint32_t wm_scratch_peak() {
    uint32_t* words = (uint32_t*)scratch.contents;
    uint32_t peak = words[2] > words[0] ? words[2] : words[0];
    words[2] = 0;
    return peak;
}

// The traps the kernels set since the last call (WP_TRAP_* of metal_crt.h), cleared (the GPU is idle after wm_sync).
uint32_t wm_traps() {
    uint32_t* traps = (uint32_t*)scratch.contents + 1;
    uint32_t bits = *traps;
    *traps = 0;
    return bits;
}

// The first loop that trapped since the last call (its id, wp_loop of metal_crt.h), plus one, or 0; cleared.
uint32_t wm_trapped_loop() {
    uint32_t* words = (uint32_t*)scratch.contents;
    uint32_t loop = words[3];
    words[3] = 0;
    return loop;
}

// Sets the loop limit of the pipelines made from now on.
void wm_set_loop_limit(uint32_t limit) { loop_limit = limit; }

}  // extern "C"
