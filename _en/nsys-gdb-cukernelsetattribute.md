---
layout: post
title: "Finding and fixing a blocking CUDA API (cuKernelSetAttribute) with nsys and gdb"
date: 2026-04-25
related_posts: false
toc:
  sidebar: left
ref: nsys-gdb-cukernelsetattribute
lang: en
---

{% include lang_switch.liquid ref="nsys-gdb-cukernelsetattribute" current="en" %}

> Author's note: this post records how, as a CUDA newcomer, I ran into a strange blocking behavior, located it with Nsight Systems, used GDB to understand how the API actually behaves, and finally fixed it cleanly with a "warmup".

## 1. The symptom: "fake asynchrony" under GreenContext

We use CUDA **GreenContext** to split the 132 SMs of an H200 into two independent partitions:

- `streamA` → runs a **very long kernel** (for example, a large matrix multiplication)
- `streamB` → runs `F.linear()` (a GEMM-like kernel)

Ideally, kernels on the two streams are **truly concurrent** and do not interfere. In practice:

> A **very long** `cuKernelSetAttribute` call shows up on `streamB`. It stays blocked until the long kernel on `streamA` finishes.

![linear_block](/assets/img/posts/nsys-gdb/linear_block.png){: .img-fluid }

This wastes GPU resources and makes GreenContext isolation meaningless. To understand **why**, I had to start from the most basic API.

---

## 2. Understanding `cuKernelSetAttribute`: signature and synchronization semantics

### 2.1 API prototype (from the CUDA Driver API documentation)

```c
CUresult cuKernelSetAttribute(
    CUfunction_attribute attrib,  // attribute to set
    int val,                       // attribute value
    CUfunction kernel,            // kernel handle (think: function pointer)
    CUdevice dev                  // device ordinal
);
```

**Parameters**:

- `CUfunction_attribute attrib`: which intrinsic attribute of the kernel to modify. Common ones:
  - `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` (value 8): the maximum dynamic shared memory the kernel may use.
  - `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED` (value 14): whether non-portable cluster sizes are allowed.
- `int val`: the attribute value, for example the shared memory size in bytes.
- `CUfunction kernel`: **the key one**. `CUfunction` is an opaque handle for a compiled CUDA kernel (similar to a function pointer). You need this handle to modify the kernel's attributes.
- `CUdevice dev`: the GPU device (relevant with multiple GPUs).

**Return value**: `CUresult`; `CUDA_SUCCESS` on success, otherwise an error code.

### 2.2 Synchronization semantics: the hint in the official docs

> The official note says: *"The API has **stricter locking** requirements in comparison to its legacy counterpart `cuFuncSetAttribute()` due to **device-wide semantics**."*

In other words, because this newer API has **device-wide semantics**, it locks more strictly than the legacy `cuFuncSetAttribute`.

**What does this mean?**  
When any thread, on any stream, calls `cuKernelSetAttribute` to modify a kernel attribute, it **places a global barrier on the whole device**: all previously submitted GPU work must finish before the attribute can be changed safely. That is why this call on `streamB` is blocked by the long kernel running on `streamA`.

> Had I read this paragraph right away, I would not have spent days guessing. The first step is always: **read the official documentation**.

### 2.3 The key question: is `CUfunction kernel` unique?

A `CUfunction` stands for a specific kernel instance. If I call the same kernel several times (say, `F.linear` with the same shapes), the corresponding `CUfunction` pointer should be **the same**. So:

> If the attribute only has to be set once, does the second call of the same kernel no longer need `cuKernelSetAttribute`?

If this holds, I only need to **warm up** once at program start so that every kernel has its attributes set. The real computation afterwards would never block on `cuKernelSetAttribute`, and concurrency would be restored.

**How to verify it?** I had to observe how many times `cuKernelSetAttribute` is called at runtime, when, and for which kernel. That calls for **GDB**.

---

## 3. Observing the calls with GDB: arguments, timing, return values

Few tutorials show how to trace CUDA Driver API calls dynamically with GDB. I worked out a scripted method that turned out to be very effective.

### 3.1 A debuggable Python program (PyTorch + CUDA)

We write a small Python script that mimics the two-stream setup under GreenContext and runs `F.linear` repeatedly (the first round acts as warmup).

```python
import torch
import torch.nn.functional as F

# assume the streams of the two green contexts already exist
stream_b = torch.cuda.Stream()

# prepare data
weight = torch.randn(4096, 7168, device='cuda')
input_b = torch.randn(16, 7168, device='cuda')

# two rounds: the first is warmup, the second is real
for repeat in range(2):
    print(f"\n[shape] repeat={repeat}")
    with torch.cuda.stream(stream_b):
        for _ in range(10):
            out = F.linear(input_b, weight)  # triggers a series of CUDA API calls
    torch.cuda.synchronize()
```

### 3.2 A GDB automation script: breakpoints and argument printing

We want to:

- break at `cuKernelSetAttribute` and `cuKernelGetAttribute`;
- print the **arguments** (attribute, value, kernel pointer) and the **precise time** automatically;
- optionally inspect the call stack with `bt`;
- continue without interrupting the program.

Create `trace_cuda.gdb`:

```gdb
set pagination off
set confirm off
set breakpoint pending on

# helper: print a nanosecond timestamp
define print_time
  shell date +%S.%N
end

# breakpoint: cuKernelSetAttribute
break cuKernelSetAttribute
commands
  silent
  printf "\n>>> [GDB-TRACE] [cuKernelSetAttribute] Time: "
  print_time
  # x86-64 calling convention: rdi=attrib, rsi=val, rdx=kernel, rcx=dev
  printf "  attrib=%-2d  val=%-8d  kernel=0x%lx  dev=%d\n", $rdi, $rsi, $rdx, $rcx
  continue
end

# breakpoint: cuKernelGetAttribute
break cuKernelGetAttribute
commands
  silent
  printf ">>> [GDB-TRACE] [cuKernelGetAttribute] attrib=%-2d  kernel=0x%lx\n", $rsi, $rdx
  continue
end

printf "GDB Automation Ready. Starting Program...\n"
run
```

**Key points**:

- `silent`: suppresses the default stop message at each breakpoint, keeping the output clean.
- `print_time`: calls a shell command for seconds.nanoseconds, precise enough to order the API calls.
- Registers and arguments (System V AMD64 ABI):
  - `rdi` → 1st argument (`attrib`)
  - `rsi` → 2nd argument (`val`)
  - `rdx` → 3rd argument (`kernel`)
  - `rcx` → 4th argument (`dev`)
  - `cuKernelGetAttribute` is handled similarly.

### 3.3 Running GDB and reading the output

```bash
gdb -x trace_cuda.gdb --args python test_greenctx.py
```

The output looks like this (excerpt):

```
[shape] repeat=0
>>> [GDB-TRACE] [cuKernelGetAttribute] attrib=8   kernel=0x5c64f6a0
>>> [GDB-TRACE] [cuKernelSetAttribute] Time: 52.010133726  attrib=8   val=180676   kernel=0x5c64f6a0  dev=0
>>> [GDB-TRACE] [cuKernelGetAttribute] attrib=14  kernel=0x5c64f6a0
>>> [GDB-TRACE] [cuKernelSetAttribute] Time: 52.065440659  attrib=14  val=1        kernel=0x5c64f6a0  dev=0
... (many GetAttribute calls follow, no SetAttribute)
[shape] repeat=1
>>> [GDB-TRACE] [cuKernelGetAttribute] attrib=8   kernel=0x5c64f6a0
>>> [GDB-TRACE] [cuKernelGetAttribute] attrib=14  kernel=0x5c64f6a0
... (only Get, no Set)
```

**Observations**:

1. For the **same kernel pointer** `0x5c64f6a0`, the first round (repeat=0) shows two `cuKernelSetAttribute` calls (attrib=8 and 14).
2. **The second round (repeat=1) has no `cuKernelSetAttribute` at all**, only `cuKernelGetAttribute`.
3. This confirms that each kernel's attributes are **set only once, on first use**; later reuse does not trigger device-wide synchronization.

### 3.4 Why the GDB method gets to the root

- **Timing**: the Set happens when `F.linear` first executes, not at the instant of kernel launch but earlier, during attribute query and setup.
- **Arguments**: knowing which attributes are set (8 and 14) and their values (for example 180676 bytes of dynamic shared memory), we can ask further whether launch parameters could be adjusted to avoid setting some of them.
- **Kernel handle**: across runs, `F.linear` with the same shapes always reuses the same kernel handle, which is the basis for warmup.

---

## 4. The fix: warmup

Given these findings, the fix is very simple:

> Before the real concurrent work starts, run the same operations once on each stream with dummy data, so every kernel has its attributes set.

Example:

```python
# warmup phase
with torch.cuda.stream(stream_b):
    dummy = torch.randn(1, 7168, device='cuda')
    _ = F.linear(dummy, weight)   # triggers cuKernelSetAttribute

torch.cuda.synchronize()  # wait for warmup to finish

# real concurrent run
with torch.cuda.stream(stream_a):
    long_kernel()          # long-running task
with torch.cuda.stream(stream_b):
    for real_input in real_inputs:
        _ = F.linear(real_input, weight)  # no longer blocks
```

Verified again with Nsight Systems: `cuKernelSetAttribute` appears during warmup (no long kernel is running, so nothing is blocked), disappears entirely from the real phase, and the two streams run truly concurrently.

---

## 5. Summary and reflections

### 5.1 What I learned

| Question | Answer |
|------|------|
| Why does `cuKernelSetAttribute` block? | It takes a device-wide lock and waits for all earlier GPU work. |
| What is `CUfunction kernel`? | A handle to a kernel; the same kernel reuses the same handle. |
| How to tell that an API was called, and with what arguments? | GDB breakpoints plus register printing (`rdi, rsi, rdx, rcx`). |
| How to avoid the blocking? | Warmup: call the kernel once during a serial phase. |

### 5.2 Takeaways

- **Read the docs first**: reading the synchronization semantics of `cuKernelSetAttribute` earlier would have saved at least 80% of the guessing.
- **nsys gives the macro view**: it quickly shows which API is blocking.
- **gdb gives the micro evidence**: arguments, call counts and timing are the basis for reasoning.
- **Think in warmups**: many one-time costs (JIT compilation, memory pool initialization, kernel attribute setup) can be avoided by warming up. It is a general optimization technique.

### 5.3 Advice for readers

If you hit a similar CUDA blocking problem, try these steps:

1. Capture a timeline with **Nsight Systems** to find the API you are stuck in.
2. **Read the official documentation** to understand its synchronization semantics.
3. **Write a GDB script** that breaks on the API and observe arguments and call patterns.
4. **Ask**: does this API have to be called every time, or only once? If only once, warm up.
