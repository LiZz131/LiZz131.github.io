---
layout: post
title: "One kernel call in SGLang, using FlashAttention as an example (Part 1): from Python to flash_ops.abi3.so"
date: 2026-09-13
related_posts: false
toc:
  sidebar: left
mermaid:
  enabled: true
  zoomable: true
ref: sglang-python-cuda-fa
lang: en
---

{% include lang_switch.liquid ref="sglang-python-cuda-fa" current="en" %}

**All paths below are relative to the sglang / sgl-kernel source trees. In an installed Python package, flash_ops\*.so sits next to flash_attn.py in the directory that `import sgl_kernel` resolves to.**

---

## 0. Overview

In a FlashAttention-3 (FA3 below) call, **the only thing that happens every time is the table lookup**; the two steps before it are done once per process, when the extension is first loaded:

- **Once per process** (on the first `import flash_ops`, back to back within the same dlopen):
    - **dlopen**: CPython dlopens the extension `flash_ops.abi3.so` into the process
    - **Registration**: before dlopen returns, this .so uses the constructor of a C++ global object (something like `static static const torch::detail::TorchLibraryInit TORCH_LIBRARY_FRAGMENT_static_init_sgl_kernel_2(...)`) to register the operator `sgl_kernel::fwd` with the PyTorch dispatcher
- **On every attention computation:**
    - **Lookup and compute**: in Python, `torch.ops.sgl_kernel.fwd.default(...)` looks up the table, goes to `mha_fwd` in C++, then launches the CUDA kernel

**Importing again in the same process, or running attention any number of times, neither dlopens nor registers again. If you replace the .so on disk without starting a new process, the old one is still what runs.**

---

The source involves **two separate systems**. The word `sgl_kernel` appears in both, but it does not refer to the same thing (see Section 2):

| System | Import system (CPython) | Dispatcher (PyTorch) |
|---|---|---|
| What it does | Finds modules on disk, loads .py / .so | Picks an implementation by operator name and device |
| Typical code | `from sgl_kernel import flash_ops` | `torch.ops.sgl_kernel.fwd.default(...)` |
| What sgl_kernel is | A Python package name (directory + `__init__.py`) | A library name in the operator table (the string in TORCH_LIBRARY_FRAGMENT) |
| Corresponds to | Files in the package directory | An operator table inside the process |

The same code may first `import sgl_kernel` and then write `torch.ops.sgl_kernel`. They look like one thing, but the first finds a package on disk and the second queries PyTorch's registry. No .py file has a `def` for `fwd` or `default`, so it is normal that a search finds none.

---

## 1. Call chain

The FA3 entry point in sglang is `python/sglang/srt/layers/attention/flashattention_backend.py`:

```python
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
```

The wrapper is in `sgl-kernel/python/sgl_kernel/flash_attn.py`. After installation, the interpreter loads the file of the same name in the package directory. It first does something that seems to have no obvious purpose (but is in fact indispensable):

```python
try:
    from sgl_kernel import flash_ops ### line 1 ###
except:
    raise ImportError(
        "Can not import FA3 in sgl_kernel. Please check your installation."
    )
```

**When attention is actually computed:**

```python
out, softmax_lse, *rest = torch.ops.sgl_kernel.fwd.default( ### line 2 ###
    q, k_cache, v_cache, ...
)
```

These are the two consecutive steps in `flash_attn.py`, matching the two columns of the table above:

```mermaid
flowchart LR
  subgraph wrap [Python wrapper]
    A["flashattention_backend.py"]
    B["sgl_kernel/flash_attn.py"]
    A --> B
  end
  subgraph ops [torch.ops registry]
    C["sgl_kernel.fwd.default"]
  end
  subgraph cuda [C++ / CUDA]
    D["hopper/flash_api.cpp<br/>mha_fwd"]
    E["hopper/*.cu"]
    D --> E
  end
  B -->|"load: from sgl_kernel import flash_ops<br/>dlopen .so, register ops"| C
  B -->|"call: fwd.default(...)"| C
  C --> D
```

> **Note:**  
> torch.ops is not a .py file. It is PyTorch's Python entry point to the dispatcher (think of the dispatcher as PyTorch's operator registry and router).  
> The loading for `line 1` happens when flash_attn.py is imported (standard Python import behavior), once per process;
> the call for `line 2` happens during attention, on every forward.  

---

## 2. Lines 1 and 2 in detail

```python
from sgl_kernel import flash_ops          # loading line: import the extension
torch.ops.sgl_kernel.fwd.default(...)     # call line: look up the table, run the kernel
```

Both lines contain `sgl_kernel`, but they do not denote the same object, and they could perfectly well be given different names.

### 2.1 What `from sgl_kernel import flash_ops` means

- This is a standard CPython import and has nothing to do with Torch.
- **sgl_kernel**: an installed Python package (locate it with `python -c "import sgl_kernel, os; print(os.path.dirname(sgl_kernel.__file__))"`).
- **flash_ops**: a submodule of that package. The source has no flash_ops.py; instead, CMake puts **`flash_ops.abi3.so`** into the package directory at install time, and the interpreter loads it as an extension module.

**What CPython does on `from sgl_kernel import flash_ops`:**

1. Finds the package directory
2. dlopens the `flash_ops*.so` next to it
3. The module has almost no Python methods; the point of the import is to load the .so into the process so its C++ code can register operators

Naturally, the next questions are how `flash_ops.abi3.so` is built and how it is used.

**Try it:**  
*Locate the sgl_kernel directory:*

```bash
python -c "import sgl_kernel, os; print(os.path.dirname(sgl_kernel.__file__))"
```

*Contents of an installed sgl_kernel package (example):*

```text
sgl_kernel/
    __init__.py
    flash_attn.py              ← plain Python (both lines live here)
    flash_ops.abi3.so          ← this is what the loading line opens
    flashmla_ops.abi3.so
    spatial_ops.abi3.so
    sm90/
    sm100/
    ...
```

---

### 2.2 What `torch.ops.sgl_kernel.fwd.default(...)` means

- This looks up PyTorch's **operator table**; it does not import a subpackage called torch.ops.

To go further, check `sgl-kernel/CMakeLists.txt` to see how `flash_ops.abi3.so` is compiled, which leads to `sgl-kernel/csrc/flash_extension.cc`.  
There is no `def fwd` on the Python side; the registration happens in this C++ file:

```cpp
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {   // library name → torch.ops.sgl_kernel
  m.def(
      "fwd(Tensor   q,"                   // operator name → .fwd
      "    Tensor   k,"
      "    Tensor   v,"
      // ... remaining args follow the order passed by flash_attn.py ...
      "    Tensor?  sinks"
      ") -> (Tensor, Tensor, Tensor, Tensor)");

  m.impl("fwd", torch::kCUDA, make_pytorch_shim(&mha_fwd));  // on GPU, goes to mha_fwd
}

REGISTER_EXTENSION(flash_ops)             // only provides PyInit_flash_ops; the module has no fwd
// the macro is expanded in a later section
```

#### Piece-by-piece correspondence with the call line:

| Python side | flash_extension.cc | Meaning |
|---|---|---|
| torch.ops | Python entry point of the PyTorch dispatcher | Python entry point of the dispatcher |
| .sgl_kernel | `TORCH_LIBRARY_FRAGMENT(sgl_kernel, m)` | Library name in the registry |
| .fwd | `m.def("fwd(...)")` and `m.impl(...)` | Operator name |
| .default | Schema written as "fwd(...)" rather than "fwd.foo(...)" | Fixed Python name of the unnamed overload |
| The function doing the work | `make_pytorch_shim(&mha_fwd)` | `mha_fwd` in hopper/flash_api.cpp |

**So the call line means:**  
go to the operator table in the process, take the registered CUDA implementation of sgl_kernel::fwd, and call it.

***Note:***  
If the loading line did not succeed, the call line fails, because there is no sgl_kernel.fwd in the table yet. `import torch` is not enough: it only registers ATen and the like, and does not load flash_ops.abi3.so.  
`FRAGMENT` means other .so files (such as common_ops) can add more operators to the same sgl_kernel library.

---

### 2.3 Why both places say `sgl_kernel`

- **The names merely coincide**; nothing binds them automatically. If the C++ said `TORCH_LIBRARY_FRAGMENT(banana, m)`,  
  the call line would become `torch.ops.banana.fwd`, while the loading line would still be `from sgl_kernel import flash_ops`.
- The dispatcher does not use flash_attn as the library name because sgl-kernel is a whole kernel library (rmsnorm, moe, sampling, FA3, ...), and all operators go into one namespace.
- FA is just one binary in it, so the file is called flash_ops.abi3.so and the operator sgl_kernel::fwd.
- The pip distribution name uses a hyphen, sgl-kernel; the import must use an underscore, sgl_kernel.

---

## 3. When the import happens

How CPython treats modules:

- On first import, it executes the `.py` file from top to bottom, loading recursively
- `def` only creates a function object; the body does not run
- The finished module goes into sys.modules; importing again in the same process does not rerun it

For this call chain:

1. Somewhere (for example when importing flashattention_backend.py) this runs:  
   `from sgl_kernel.flash_attn import flash_attn_with_kvcache`
2. The whole of flash_attn.py is executed, including  
   `from sgl_kernel import flash_ops`
3. Only now is flash_ops.abi3.so dlopened and the operator registered
4. Later, some forward calls `flash_attn_with_kvcache(...)`, and only then does `fwd.default(...)` launch the kernel

**In short: the .so is loaded at import time; the kernel runs at forward time.**

---

**Test it yourself:**

```python
import sys
print("before", "sgl_kernel.flash_attn" in sys.modules)
from sgl_kernel.flash_attn import flash_attn_with_kvcache
import sgl_kernel.flash_attn as fa
import sgl_kernel.flash_attn as fa2
print("same object", fa is fa2)
import sgl_kernel.flash_ops as fo
print(fo.__file__)
print([x for x in dir(fo) if not x.startswith("_")])  # should list almost no public names
```

> The flash_ops module has almost no methods. You import it not to call flash_ops.fwd(...), only to load the .so into the process.

---

## 4. The `.so` file name vs. `PyInit_flash_ops`

- The two names **must match**, but they are determined by separate logic. The requirement comes from how CPython loads a `.so`: when it dlopens `var.so`, it calls `PyInit_var()` by default, so the **file name** and the **CPython entry symbol** must correspond.

**The file name is decided by CMake** (sgl-kernel/CMakeLists.txt):

```cmake
Python_add_library(flash_ops MODULE USE_SABI ${SKBUILD_SABI_VERSION} WITH_SOABI ${FLASH_SOURCES})
install(TARGETS flash_ops LIBRARY DESTINATION "sgl_kernel")
```

- The target is flash_ops → the basename is also flash_ops
- WITH_SOABI + USE_SABI → the usual suffix flash_ops.abi3.so (stable ABI)
- DESTINATION "sgl_kernel" → installed into the package directory, so CPython can `from sgl_kernel import flash_ops`

**The CPython entry symbol is decided by a macro** (`sgl-kernel/include/sgl_flash_kernel_ops.h`):

```c
#define REGISTER_EXTENSION(NAME) \
  PyMODINIT_FUNC CONCAT(PyInit_, NAME)() { \
    static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, STRINGIFY(NAME), nullptr, 0, nullptr}; \
    return PyModule_Create(&module); \
  }
```

`REGISTER_EXTENSION(flash_ops)` at the end of `flash_extension.cc` expands to `PyInit_flash_ops()`, which creates a module named "flash_ops" with an empty method table.

Check the symbol in the .so:

```bash
nm -D flash_ops.abi3.so | grep PyInit_flash_ops
```

---

**What the .so contains**:

- This .so is **not just** `flash_extension.cc`; the same target also links the FA3 implementation:

```cmake
set(FLASH_SOURCES
    "csrc/flash_extension.cc"
    "${repo-flash-attention_SOURCE_DIR}/hopper/flash_prepare_scheduler.cu"
    "${repo-flash-attention_SOURCE_DIR}/hopper/flash_api.cpp"
    "${repo-flash-attention_SOURCE_DIR}/hopper/flash_fwd_combine.cu"
    "${FA3_GEN_SRCS}"   # many sm90 .cu files in hopper/instantiations
)
```

- `repo-flash-attention` points to the FA3 hopper sources (flash_api.cpp and others)
- `mha_fwd` is in hopper/flash_api.cpp
- `flash_extension.cc` is only glue: it registers the schema and points the CUDA implementation at mha_fwd

---

## 5. dlopen and construction of static objects in C++

- dlopen is not a syscall but a function of libc / the dynamic linker: it maps an ELF file on disk into the current process (using open, mmap and so on internally)
- Python's `import flash_ops` is one explicit load

**Key point:** C++ objects at namespace scope, i.e. static objects, are constructed when the library is mapped (dlopen). Their constructors run without any business function being called. The `flash_extension.cc` code above (shown below) essentially constructs a static object whose constructor contains `m.def` and `m.impl`, which register the kernel with the dispatcher behind torch.ops.

```cpp
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def(
      "fwd(Tensor   q,"
      "    Tensor   k,"
      "    Tensor   v,"
      // ... remaining args follow the order passed by flash_attn.py ...
      "    Tensor?  sinks"
      ") -> (Tensor, Tensor, Tensor, Tensor)");

  m.impl("fwd", torch::kCUDA, make_pytorch_shim(&mha_fwd));
}
```

---

**The `Printer` example below helps to understand dlopen and to distinguish it from NEEDED**

> print_when_load.cpp

```cpp
#include <cstdio>
struct Printer {
  Printer() { std::fprintf(stderr, "[ctor] static Printer constructed\n"); }
};
static Printer g_printer;

extern "C" void hello() { std::fprintf(stderr, "[hello] called\n"); }
```

### A. Explicit dlopen (Python import is this kind)

> main_explicit_dlopen.cpp

```cpp
#include <cstdio>
#include <dlfcn.h>

int main() {
  std::fprintf(stderr, "[main] before dlopen\n");
  void* h = dlopen("./libprint_when_load.so", RTLD_NOW);
  if (!h) {
    std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }
  std::fprintf(stderr, "[main] dlopen returned\n");
  auto hello = reinterpret_cast<void (*)()>(dlsym(h, "hello"));
  hello();
  return 0;
}
```

### B. Recorded as ELF NEEDED at link time (loaded at process startup)

> main_linked.cpp

```cpp
#include <cstdio>
extern "C" void hello();

int main() {
  std::fprintf(stderr, "[main] entered main()\n");
  hello();
  return 0;
}
```

**Build and run** (A uses a relative dlopen path, so run it in the directory containing the .so):

```sh
g++ -fPIC -shared -o libprint_when_load.so print_when_load.cpp
g++ -o main_explicit main_explicit_dlopen.cpp -ldl
g++ -o main_linked main_linked.cpp ./libprint_when_load.so

./main_explicit
./main_linked

readelf -d main_explicit | grep NEEDED   # should not list libprint_when_load
readelf -d main_linked   | grep NEEDED   # should be listed
```

**Reading the logs:**

#### A:

```
[main] before dlopen
[ctor] static Printer constructed    ← before dlopen returns; hello not yet called
[main] dlopen returned
[hello] called
```

#### B:

```
[ctor] static Printer constructed    ← before entering main()
[main] entered main()
[hello] called
```

**Back to sglang:**

- `from sgl_kernel import flash_ops` corresponds to A. Loading happens when this line executes: not when the Python process starts, and not at the first `fwd(...)`
- `import torch` brings in the libtorch .so files, which register aten and others. It does not load flash_ops.abi3.so, so torch.ops.sgl_kernel.fwd is not yet available at that point

`TORCH_LIBRARY_FRAGMENT` is like the static Printer. The constructor runs the registration function directly:

```cpp
TorchLibraryInit(...) : lib_(kind, ns, k, file, line) {
  fn(lib_);  // immediately runs the code in your braces: m.def / m.impl
}
```

The macro generates a `static const torch::detail::TorchLibraryInit ...`. The object lives in the data segment of flash_ops.abi3.so; until the file is mmapped into the process, it does not exist and is not constructed.

**Who controls what:**

| Who | Controls |
|---|---|
| Dynamic linker | Runs .init_array before dlopen returns (C++ static construction → registers fwd) |
| CPython | Only after dlopen does it dlsym("PyInit_flash_ops") and call it (creates an empty module) |
| Your import statement | When this dlopen is issued |

The order is **fixed**: operator registration first, then PyInit_flash_ops.

---

## 6. Dispatcher: one table, two moments

```python
table["sgl_kernel"]["fwd"]["CUDA"] = make_pytorch_shim(&mha_fwd)
```

- Write: static construction when flash_ops.abi3.so is dlopened
- Read: `torch.ops.sgl_kernel.fwd.default(...)` in forward  
  The tensors are on the GPU, the dispatch key matches torch::kCUDA, and execution enters mha_fwd

- `fwd` is the operator name from `m.def("fwd(...)")`. When the schema has no suffixed overload such as `fwd.foo`, the Python side calls it "default"
- The half-page registration in `sgl-kernel/csrc/flash_extension.cc`:

```cpp
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("fwd(Tensor q, Tensor k, Tensor v, ... ) -> (Tensor, Tensor, Tensor, Tensor)");
  m.impl("fwd", torch::kCUDA, make_pytorch_shim(&mha_fwd));
}
REGISTER_EXTENSION(flash_ops)
```

- FRAGMENT: lets several .so files (common_ops, flash_ops, ...) append to the same sgl_kernel namespace
- m.def: declares the schema (argument types, optionals, a 4-tuple return)
- m.impl: attaches the CUDA implementation to mha_fwd (defined in hopper/flash_api.cpp); make_pytorch_shim converts types
- REGISTER_EXTENSION: an empty PyInit_flash_ops that exposes no fwd on the module

`sgl_kernel/__init__.py` loads common_ops (rmsnorm and so on). **For FA3 you still have to import flash_ops, otherwise fwd never enters the table**.
