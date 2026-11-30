---
layout: post
title: "理解 sglang 里的一次 kernel 调用，以FA为例（一）：从 Python 到 flash_ops.abi3.so"
date: 2026-09-13
tags: [AI-infra, SGLang]
related_posts: false
toc:
  sidebar: left
mermaid:
  enabled: true
  zoomable: true
ref: sglang-python-cuda-fa
---

{% include lang_switch.liquid ref="sglang-python-cuda-fa" current="zh" %}

**下面提到的路径都是 sglang / sgl-kernel 源码树里的相对位置。装好的 Python 包在 import sgl_kernel 对应的目录下，和 flash_attn.py 放在一起的是 flash_ops\*.so。**

---

## 0. Overview

一次 FlashAttention-3（后简称 FA3）调用，**真正每次都会走的只有查表**；前面两步是本进程第一次加载扩展时一次性做完的：

- **每进程一次**（第一次 `import flash_ops` 时，在同一次 dlopen 里接连发生）：
    - **dlopen**：CPython 把扩展 `flash_ops.abi3.so` dlopen 进进程
    - **登记**：这个 .so 在 dlopen 返回前，靠 C++ 全局对象的构造函数（类似 `static static const torch::detail::TorchLibraryInit TORCH_LIBRARY_FRAGMENT_static_init_sgl_kernel_2(...)`），把算子 `sgl_kernel::fwd` 登记进 PyTorch dispatcher
- **每次做 attention 计算都会做：**
    - **查表+计算**：Python 里 `torch.ops.sgl_kernel.fwd.default(...)` 查表，走到 C++ 的 `mha_fwd`，再 launch CUDA kernel

**同一进程里再 import、再跑无数次 attn，也不会重新 dlopen，也不会重新登记。如果换了磁盘上的 .so 而不开新进程，跑的仍是旧那份。**

---

源码里是**两套系统**。两套里都出现了 `sgl_kernel` 这个词，但不是同一个东西（第 2 节展开）：

| 系统         | import 系统（CPython）         | dispatcher（PyTorch）    |
|--------------|-------------------------------|-------------------------|
| 干什么       | 按磁盘找模块、加载 .py / .so   | 按算子名 + 设备选实现    |
| 典型代码     | `from sgl_kernel import flash_ops` | `torch.ops.sgl_kernel.fwd.default(...)` |
| sgl_kernel 是 | Python 包名（目录 + __init__.py） | 算子表上的库名（TORCH_LIBRARY_FRAGMENT 那个字符串）    |
| 对应什么     | 包目录里的文件                 | 进程里的一张算子表      |

同一段代码里先 `import sgl_kernel`，再写 `torch.ops.sgl_kernel`，看起来像一回事，其实前一个是找磁盘上的包，后一个是查 PyTorch 的注册表。`fwd` 和 `default` 在任何 .py 里都没有 def，搜不到是正常的。

---

## 1. 调用链

FA3 在 sglang 入口在 `python/sglang/srt/layers/attention/flashattention_backend.py`：

```python
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
```

包装在 `sgl-kernel/python/sgl_kernel/flash_attn.py`。安装后，解释器加载的是包目录下的同名文件。它先做一件没有明确意义的事（实际上是必不可少的）：

```python
try:
    from sgl_kernel import flash_ops ### line 1 ###
except:
    raise ImportError(
        "Can not import FA3 in sgl_kernel. Please check your installation."
    )
```

**真正算 attention 时：**

```python
out, softmax_lse, *rest = torch.ops.sgl_kernel.fwd.default( ### line 2 ###
    q, k_cache, v_cache, ...
)
```

`flash_attn.py` 连续两步，对应下表的两列：

```mermaid
flowchart LR
  subgraph wrap [Python 包装]
    A["flashattention_backend.py"]
    B["sgl_kernel/flash_attn.py"]
    A --> B
  end
  subgraph ops [torch.ops 注册表]
    C["sgl_kernel.fwd.default"]
  end
  subgraph cuda [C++ / CUDA]
    D["hopper/flash_api.cpp<br/>mha_fwd"]
    E["hopper/*.cu"]
    D --> E
  end
  B -->|"加载：from sgl_kernel import flash_ops<br/>dlopen .so、登记算子"| C
  B -->|"调用：fwd.default(...)"| C
  C --> D
```

> **需要注意的是：**  
> torch.ops 并不是某个 .py 文件，而是 PyTorch 给 dispatcher 的 Python 入口（dispatcher 可以理解为pytorch的算子注册表和分发器）。  
> `line 1` 对应的加载发生在: import flash_attn.py 的时候(这是 python import 的语法和规范)，每进程只做一次;
> `line 2` 对应的调用发生在: attention 时，每次 forward 都会走。  

---

## 2. line 1/2 详细解释

```python
from sgl_kernel import flash_ops          # 加载行：import 扩展
torch.ops.sgl_kernel.fwd.default(...)     # 调用行：查表跑 kernel
```

两句里都有 `sgl_kernel`，两者并不表示同一个对象, 也完全可以通过合理的方法进行不一致的命名.

### 2.1 `from sgl_kernel import flash_ops` 是什么意思

- 这是标准 CPython 的 import，和 Torch 无关。
- **sgl_kernel**：是已经安装好的 Python 包（`python -c "import sgl_kernel, os; print(os.path.dirname(sgl_kernel.__file__))"` 即可查找）。
- **flash_ops**：这个包下的子模块。源码里实际上没有 flash_ops.py，但是安装时 CMake 把 **`flash_ops.abi3.so`** 放进包目录，解释器把它当扩展模块加载。

**CPython 进程在 `from sgl_kernel import flash_ops` 时：**

1. 找到包目录
2. 再 dlopen 旁边的 `flash_ops*.so`
3. 这个模块几乎没有 Python 方法，import 主要是为了把 so 载入进程，让里面的 C++ 登记算子

自然的, 下面我们关心, `flash_ops.abi3.so` 如何构建, 如何被使用...

**可以尝试运行:**  
*sgl_kernel 目录查找:*

```bash
python -c "import sgl_kernel, os; print(os.path.dirname(sgl_kernel.__file__))"
```

*已安装的 sgl_kernel 包内容（示例）：*

```text
sgl_kernel/
    __init__.py
    flash_attn.py              ← 普通 Python（加载行、调用行都写在这里）
    flash_ops.abi3.so          ← 加载行打开的就是它
    flashmla_ops.abi3.so
    spatial_ops.abi3.so
    sm90/
    sm100/
    ...
```

---

### 2.2 `torch.ops.sgl_kernel.fwd.default(...)` 是什么意思

- 这是查 PyTorch 的**算子表**，不是 import 一个叫 torch.ops 的子包

实际上, 如果要进一步深入, 只需通过 `sgl-kernel/CMakeLists.txt` 查看 `flash_ops.abi3.so` 如何编译出来, 于是下一步定位到:  `sgl-kernel/csrc/flash_extension.cc` ——  
Python 侧没有 `def fwd`，登记发生在这份 C++ 里：

```cpp
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {   // 库名 → torch.ops.sgl_kernel
  m.def(
      "fwd(Tensor   q,"                   // 算子名 → .fwd
      "    Tensor   k,"
      "    Tensor   v,"
      // ... 其余参数与 flash_attn.py 传入顺序一致 ...
      "    Tensor?  sinks"
      ") -> (Tensor, Tensor, Tensor, Tensor)");

  m.impl("fwd", torch::kCUDA, make_pytorch_shim(&mha_fwd));  // GPU 上走到 mha_fwd
}

REGISTER_EXTENSION(flash_ops)             // 只提供 PyInit_flash_ops，模块上没有 fwd
// 将在下一节展开这里的宏定义..
```

#### 和调用行逐段对应：

| Python 侧               | flash_extension.cc       | 含义                         |
|------------------------|-------------------------|------------------------------|
| torch.ops              | PyTorch dispatcher 的 Python 入口 | dispatcher 的 Python 入口  |
| .sgl_kernel            | `TORCH_LIBRARY_FRAGMENT(sgl_kernel, m)` | 注册表里的库名              |
| .fwd                   | `m.def("fwd(...)")` 及 `m.impl(...)` | 算子名                     |
| .default               | schema 写成 "fwd(...)" 而非 "fwd.foo(...)" | 无名 overload Python 固定名 |
| 真正干活的函数          | `make_pytorch_shim(&mha_fwd)` | `mha_fwd` 在 hopper/flash_api.cpp |

**所以调用行的意思是：**  
到进程中算子表上，取出已经登记好的 sgl_kernel::fwd 的 CUDA 实现并调用。

***注意：***  
如果加载行没有成功，调用行会失败：因为表里还没有对应的 sgl_kernel.fwd。`import torch` 不够，那只会登记 ATen，那些，不会加载 flash_ops.abi3.so。  
`FRAGMENT` 表示还可以有别的 .so（如 common_ops）往同一个 sgl_kernel 库加别的算子。

---

### 2.3 为什么两处都叫 `sgl_kernel`

- **碰巧同名**，没有自动绑定。C++ 若写成 `TORCH_LIBRARY_FRAGMENT(banana, m)`，  
  调用行就会变成 `torch.ops.banana.fwd`，加载行还是 `from sgl_kernel import flash_ops`
- dispatcher 不用 flash_attn 当库名，因为 sgl-kernel 是一整包 kernel 库（rmsnorm、moe、sampling、FA3……），算子都进同一 namespace
- FA 只是其中一块二进制，所以文件叫 flash_ops.abi3.so，算子叫 sgl_kernel::fwd
- pip 发行名还是用连字符：sgl-kernel。import 必须用下划线 sgl_kernel

---

## 3. Import 何时发生

CPython 对模块的行为：

- 第一次 import 时，将对应 `.py` 文件从头执行到尾, 递归加载
- def 只创建函数对象，不跑函数体
- 跑完放进 sys.modules，同一进程再 import 不重来

对于这条调用链：

1. 某处（比如 import flashattention_backend.py）执行  
   `from sgl_kernel.flash_attn import flash_attn_with_kvcache`
2. 整份 flash_attn.py 被执行，包括  
   `from sgl_kernel import flash_ops`
3. 这时才 dlopen flash_ops.abi3.so，算子被登记
4. 之后某次 forward 才调用 `flash_attn_with_kvcache(...)`，才会 `fwd.default(...)` 去 launch kernel

**也就是说：加载 .so 在 import 时；跑 kernel 在 forward 时。**

---

**可自测：**

```python
import sys
print("before", "sgl_kernel.flash_attn" in sys.modules)
from sgl_kernel.flash_attn import flash_attn_with_kvcache
import sgl_kernel.flash_attn as fa
import sgl_kernel.flash_attn as fa2
print("same object", fa is fa2)
import sgl_kernel.flash_ops as fo
print(fo.__file__)
print([x for x in dir(fo) if not x.startswith("_")])  # 业务名应几乎为空
```

> flash_ops 模块上几乎没有方法，import 它不是为了 flash_ops.fwd(...)，只是把 .so 载入进程。

---

## 4. `.so` 文件名 vs `PyInit_flash_ops`

- 两个名字**必须对应**，但分别由不同逻辑决定. 必须对应的原因与 CPython 加载 `.so` 的行为和约束有关, CPython 的行为是, dlopen `var.so` 的时候, 默认要调用 `PyInit_var()` 函数, 因此**文件名**和**CPython 入口符号**必须名称对应.

**文件名由 CMake 决定**（sgl-kernel/CMakeLists.txt）：

```cmake
Python_add_library(flash_ops MODULE USE_SABI ${SKBUILD_SABI_VERSION} WITH_SOABI ${FLASH_SOURCES})
install(TARGETS flash_ops LIBRARY DESTINATION "sgl_kernel")
```

- target 叫 flash_ops -> basename 也是 flash_ops
- WITH_SOABI + USE_SABI -> 常见后缀 flash_ops.abi3.so（稳定 ABI）
- DESTINATION "sgl_kernel" -> 安装到包目录，CPython 才能 from sgl_kernel import flash_ops

**CPython 入口符号由宏决定**（`sgl-kernel/include/sgl_flash_kernel_ops.h`）：

```c
#define REGISTER_EXTENSION(NAME) \
  PyMODINIT_FUNC CONCAT(PyInit_, NAME)() { \
    static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, STRINGIFY(NAME), nullptr, 0, nullptr}; \
    return PyModule_Create(&module); \
  }
```

`flash_extension.cc` 末尾 `REGISTER_EXTENSION(flash_ops)` 展开后就是 `PyInit_flash_ops()`，建一个名叫 "flash_ops"、方法表为空的模块。

查 so 中符号：

```bash
nm -D flash_ops.abi3.so | grep PyInit_flash_ops
```

---

**so 内容说明**：

- 这份 so **不等于** 单独的 `flash_extension.cc`，同一 target 还会链接 FA3 实现：

```cmake
set(FLASH_SOURCES
    "csrc/flash_extension.cc"
    "${repo-flash-attention_SOURCE_DIR}/hopper/flash_prepare_scheduler.cu"
    "${repo-flash-attention_SOURCE_DIR}/hopper/flash_api.cpp"
    "${repo-flash-attention_SOURCE_DIR}/hopper/flash_fwd_combine.cu"
    "${FA3_GEN_SRCS}"   # hopper/instantiations 里一堆 sm90 .cu
)
```

- `repo-flash-attention` 指向 FA3 的 hopper 源码（如 flash_api.cpp 等）
- `mha_fwd` 在 hopper/flash_api.cpp
- `flash_extension.cc` 只是胶水：登记 schema + 把 CUDA impl 指到 mha_fwd

---

## 5. 关于 dlopen 和 C++中静态对象的构造

- dlopen 不是 syscall，而是 libc/动态链接器的函数：目标是把磁盘上的 ELF 映射到当前进程（内部用 open/mmap 等）
- Python 的 `import flash_ops` 就是一次显式加载

**关键点：** C++ 命名空间作用域的对象, 或者说是静态对象，当库被映射（dlopen）时就会构造, 调用构造函数，而无需调用业务函数; 实际上, 上述 `flash_extension.cc` (也就是下面的代码) 大体行为就是, 一个静态对象被构造, 它的构造函数中就包含了: `m.def` 和 `m.impl`, 这两个函数负责将 kernel 注册到 pytorch.ops 的 Dispatcher 中.

```cpp
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def(
      "fwd(Tensor   q,"
      "    Tensor   k,"
      "    Tensor   v,"
      // ... 其余参数与 flash_attn.py 传入顺序一致 ...
      "    Tensor?  sinks"
      ") -> (Tensor, Tensor, Tensor, Tensor)");

  m.impl("fwd", torch::kCUDA, make_pytorch_shim(&mha_fwd));
}
```

---

**下面是一个 `Printer` 示例, 进一步理解 dlopen, 并且与NEEDED区分**

> print_when_load.cpp

```cpp
#include <cstdio>
struct Printer {
  Printer() { std::fprintf(stderr, "[ctor] static Printer constructed\n"); }
};
static Printer g_printer;

extern "C" void hello() { std::fprintf(stderr, "[hello] called\n"); }
```

### A. 显式 dlopen（Python import 属于这一种）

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

### B. 链接时写入 ELF NEEDED（进程启动就加载）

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

**编译与运行**（A 的 dlopen 相对路径，需在 .so 所在目录执行）：

```sh
g++ -fPIC -shared -o libprint_when_load.so print_when_load.cpp
g++ -o main_explicit main_explicit_dlopen.cpp -ldl
g++ -o main_linked main_linked.cpp ./libprint_when_load.so

./main_explicit
./main_linked

readelf -d main_explicit | grep NEEDED   # 不应出现 libprint_when_load
readelf -d main_linked   | grep NEEDED   # 应出现
```

**日志说明：**

#### A：
```
[main] before dlopen
[ctor] static Printer constructed    ← dlopen 返回前，还没调 hello
[main] dlopen returned
[hello] called
```
#### B：
```
[ctor] static Printer constructed    ← 进入 main() 之前
[main] entered main()
[hello] called
```

**带入回到 sglang 理解：**

- `from sgl_kernel import flash_ops` 相当于 A。执行到这行才加载；不是起 Python 进程时，也不是第一次 `fwd(...)` 时
- `import torch` 会带上 libtorch 那些 so，登记的是 aten 等。不会加载 flash_ops.abi3.so，所以此时 torch.ops.sgl_kernel.fwd 还不可用

`TORCH_LIBRARY_FRAGMENT` 就像 static Printer。构造函数直接跑登记函数：

```cpp
TorchLibraryInit(...) : lib_(kind, ns, k, file, line) {
  fn(lib_);  // 立刻执行你在大括号里写的 m.def / m.impl
}
```

宏会生成 `static const torch::detail::TorchLibraryInit ...`。对象放在 flash_ops.abi3.so 的数据段，文件没 mmap 进进程时，不存在也不会构造。

**控制权说明：**

| 谁           | 管什么          |
| ------------ | ---------------|
| 动态链接器    | dlopen 返回前跑完 .init_array（C++ 静态构造 → 登记 fwd）|
| CPython      | dlopen 之后才 dlsym("PyInit_flash_ops") 并调用（建空模块）|
| 你的 import 语句 | 何时发出这次 dlopen |

顺序是**死的**：先登记 op，再 PyInit_flash_ops。

---

## 6. Dispatcher：一张表，两个时刻

```python
table["sgl_kernel"]["fwd"]["CUDA"] = make_pytorch_shim(&mha_fwd)
```

- 写入：flash_ops.abi3.so 被 dlopen 时静态构造
- 读取：forward 里 `torch.ops.sgl_kernel.fwd.default(...)`  
  张量在 GPU 上，dispatch key 对上 torch::kCUDA，就进 mha_fwd

- `fwd` 是 `m.def("fwd(...)")` 的算子名。schema 没写成 `fwd.foo` 这种带后缀 overload 时，Python 侧 "default"
- `sgl-kernel/csrc/flash_extension.cc` 半页登记：

```cpp
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("fwd(Tensor q, Tensor k, Tensor v, ... ) -> (Tensor, Tensor, Tensor, Tensor)");
  m.impl("fwd", torch::kCUDA, make_pytorch_shim(&mha_fwd));
}
REGISTER_EXTENSION(flash_ops)
```

- FRAGMENT：允许 common_ops、flash_ops 等多个 .so 往同一 namespace sgl_kernel 里追加
- m.def：声明 schema（参数类型、可选、返回四元组）
- m.impl：CUDA 实现挂到 mha_fwd（定义在 hopper/flash_api.cpp）。make_pytorch_shim 转类型
- REGISTER_EXTENSION：空的 PyInit_flash_ops，不在这个模块上暴露 fwd

sgl_kernel/__init__.py 会加载 common_ops（如 rmsnorm 等）。**FA3 还要再 import flash_ops，否则 fwd 根本没进表**。