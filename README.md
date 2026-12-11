# Yokai Learning Environment

用于强化学习、蒙特卡洛树搜索和规划的 C++17 Yokai 模拟器。规则基于随任务提供的 JAX 研究环境，支持 9 张牌（9×9 棋盘）、16 张牌（10×10 棋盘）和 2–4 名玩家。接口参考 [Hanabi Learning Environment](https://github.com/google-deepmind/hanabi-learning-environment)，分别提供底层状态和面向训练的 Python 环境。

## 构建与验证

需要 C++17 编译器、CMake 3.18+ 和 Ninja。Windows 上请从 Visual Studio 的 x64 开发者命令行运行。Python 3.8+ 接口使用 pybind11，编码输出需要 NumPy。

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release
cmake --build build-release
ctest --test-dir build-release --output-on-failure
```

运行 `build-release/yokai_rollout`（Windows 上为 `yokai_rollout.exe`）测量单线程 C++ 随机 rollout 吞吐量。基准包含发牌、稀疏合法动作生成和状态更新。若只使用 C++，配置时可加 `-DYOKAI_BUILD_PYTHON=OFF`。CMake 子项目可链接 `yokai::env`。C++ 头文件和实现统一存放于 `yokai_lib/`，链接目标会自动提供该目录的头文件搜索路径。

### 与 Python/JAX 比较吞吐量

构建 Release 后，用参考仓库的 Python 环境运行以下命令。Windows 上可执行文件的名称为 `build-release/yokai_rollout.exe`。

```sh
python tests/benchmark_jax.py <参考仓库路径> build-release/yokai_rollout
```

三条路径在 CPU 上重放相同的 3 人牌局和动作序列。每步执行状态推进，并为所有玩家生成 `graph` 观测和合法动作掩码。计时采用三轮中位数，发牌与动作选择在计时前完成。C++ 复用输出缓冲区，Python pybind11 走正常的对象返回接口。JAX 使用修正后的连通性计算，合并 JIT 编译并在每步等待输出就绪，首次执行耗时单独列出。JAX 批处理吞吐量按批内环境步数合计，默认批量为 8，可通过 `--batch-size` 调整。

## pybind11 原生绑定

构建 `_yokai` 需要 Python 开发文件与 pybind11 >= 2.13；编码输出为 NumPy 数组，
运行编码及绑定测试时需要 NumPy。Python 包和 `Env` 均使用此扩展。

独立构建时默认启用 pybind11 扩展、测试与示例。依赖选择顺序为：
父项目提供的 `pybind11::module` → `find_package(pybind11 CONFIG)` →
`third_party/pybind11` submodule（固定 v3.0.1）。父项目提供的版本同样必须满足最低版本，
绑定源码会在编译时检查。可设 `YOKAI_USE_BUNDLED_PYBIND11=OFF` 禁止备用路径。

```sh
git submodule update --init third_party/pybind11
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

若使用特定 Python，传入 `-DPython_EXECUTABLE=<python路径>`；
若使用已安装的 pybind11，传入 `-Dpybind11_DIR=<cmake配置目录>`。
构建会直接组装完整的 `build/python/yokai_learning_env/` 包，包含原生扩展、
`__init__.py`、两个 `.pyi` 和 `py.typed`，不需要执行 install。
将 `build/python` 加入 `PYTHONPATH` 后即可导入。
多配置生成器分别输出到 `build/python/Release`、`build/python/Debug` 等目录，
使用与构建配置对应的目录。
作为大项目子目录构建时，也使用大项目顶层的 `build/python`，而非子项目的构建目录。
可通过 `-DYOKAI_PYTHON_OUTPUT_DIRECTORY=<目录>` 指定其他输出根目录。
Python 和类型文件会在每次构建时同步，不依赖 C++ 是否重新链接。
也可使用 `cmake --install build --prefix <安装目录>`，
扩展和 Python 包安装到 `<安装目录>/yokai_learning_env`，将 `<安装目录>` 加入 `PYTHONPATH` 即可导入。

```python
import yokai_learning_env as y

state = y.State(variant=9, players=2, seed=42)
obs = state.observe()
encoder = y.GraphEncoder()
tensors = encoder.encode(obs)  # dict[str, numpy.ndarray], 带实际张量形状
print(tensors["node_features"].shape, obs.action_mask.shape)
result = state.apply_action(state.legal_actions()[0])
```

绑定支持 `State.clone()`、显式发牌、动作编解码、独立 `Observation` 快照及六种 encoder。
返回的 NumPy 数组独立持有内存，源状态或快照销毁后仍然有效。

作为 CMake 子项目引入时，Python 绑定、测试与示例默认关闭。
C++ 核心只需链接 `yokai::env`，不依赖 Python 或 pybind11。
父项目需要自带绑定时，可在引入前启用 `YOKAI_BUILD_PYTHON`：

```cmake
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 2.13 CONFIG REQUIRED) # 或父项目自己的 add_subdirectory
set(YOKAI_BUILD_PYTHON ON CACHE BOOL "Build Yokai bindings")
add_subdirectory(yokai-learning-env)
```

其他开关为 `YOKAI_BUILD_TESTS` 和 `YOKAI_BUILD_EXAMPLES`。
父项目可关闭自带绑定，直接用自己的 pybind11 绑定 `yokai::env`。

## Python 训练

从仓库根目录运行，并设置 `$env:PYTHONPATH="$PWD/build/python"`。多配置构建使用 `$PWD/build/python/Release` 等对应目录。

```python
import random
from yokai_learning_env import Env

env = Env(variant=9, players=2, observation="graph", encode_actions=True)
obs = env.reset(seed=42)
done = False
while not done:
    action = random.choice(env.state.legal_actions(player=obs["player"]))
    obs, reward, done, info = env.step(action)
print(reward, info.success, info.clusters_at_end)
```

- `reset` 和 `step` 返回当前行动玩家的观测，其他玩家的视角可通过 `env.observe(player)` 取得。每个 episode 显式调用 `reset(seed)`。
- `obs["action_mask"]` 是定长 `uint8` 缓冲区。非行动玩家的合法动作是编号为 0 的跳过动作。终局掩码为空，即全零。向 `step` 传入非法动作会抛出 `ValueError`，状态保持原样。
- 支持 `graph`、`graph_global`、`graph_featurised`、`linear` 和 `image`。特征直接返回带实际张量形状的、行优先的 `numpy.ndarray`，数据类型为 `int16`。
- `reward` 是共享的稀疏奖励。 `info.dense_reward` 属于 `info.actor`，包括首次查看、连通色组变化和提示正确性。 `info.success` 反映色组是否全部连通，可能在终局前变为真。训练策略输入可只使用观测和动作掩码。

## C++ 规划

`state.ToString()` 会生成包含隐藏牌色的纯文本棋盘，适合调试。Python 用 `print(env.state)` 查看同一视图。

用 `state.LegalActions(player)` 可直接取得 `std::vector<int>`。需要复用缓冲区的搜索代码也可以传入自己的数组。

```cpp
#include <array>
#include "yokai.h"

void Expand(const yokai::State& state) {
  std::array<int, yokai::kMaxActions> actions;
  const int count = state.LegalActions(state.CurrentPlayer(), actions.data());
  for (int i = 0; i < count; ++i) {
    auto child = state;
    if (const auto result = child.ApplyAction(actions[i])) {
      // 在 child 上继续模拟，或用 *result 更新搜索树。
    }
  }
}
```

`State` 使用定长存储，可按值复制。状态推进、缓冲区版的合法动作枚举和观测编码使用栈上或调用方提供的缓冲区。 `Reset(seed)` 适合可复现的 C++ 实验，`Reset(deal)` 可导入指定牌局并返回是否成功。 `ApplyAction` 用 `std::optional<StepResult>` 报告非法动作。Python 的对应接口是 `State.clone()` 和 `State.reset_deal(colors, hints)`。复制包含原牌局的隐藏信息，适用于给定牌局的搜索。部分可观测规划可为每个模拟传入与其信念一致的发牌样本。

C++ 代码使用 Google C++ Style。仓库内的 `.clang-format` 配置可供编辑器和命令行格式化工具共用。

## Observation 与 Encoder

参照 HLE 的职责划分，`State` 只维护完整牌局和规则；
`Observation(state, player)` 创建独立的玩家视角快照，隐藏不可见牌色和未翻开的提示。
快照包含公开位置、邻接关系、锁定状态、最近动作和该玩家的合法动作，源状态推进或重置后仍然有效。
历史牌色选项属于观测配置，不存储在 `State` 中。
C++ 可用 `Observation(state, player, true)` 保留当前玩家曾看过的颜色；
Python 对应 `state.observe(player, past_colors_revealed=True)`。
`Env(past_colors_revealed=True)` 会将该选项用于每次生成观测。
`State` 构造函数只接收牌局规格、人数和种子；查看历史仍保存在状态中，
用于首次查看奖励及不同玩家视角的生成。

`ObservationEncoder` 提供 `Fields`、`Size`、`Encode`、`Write` 和 `WriteField`。
每种完整观测格式由独立类实现：`GraphEncoder`、`GlobalGraphEncoder`、
`FeaturisedGraphEncoder`、`LinearEncoder`、`ImageEncoder` 和 `ActionEncoder`。
每个类管理自己的字段和编码逻辑；公共节点特征、图邻接和位置写入在内部复用。
`Fields(obs)` 返回各字段的名称与张量形状。`Encode` / `Write` 按该顺序拼接全部字段，
每个字段采用行优先 `int16` 存储；`WriteField` 可单独写入指定字段。
输出缓冲区需容纳 `Size(obs)` 或指定字段的 `TensorSpec::Size()` 个元素。
未知字段名会抛出 `std::invalid_argument`。encoder 只接收 `Observation`。

```cpp
#include "observation_encoder.h"

yokai::Observation obs(state, state.CurrentPlayer());
yokai::GraphEncoder encoder;
auto fields = encoder.Fields(obs);  // node_features、adjacency_matrix、positions
auto encoded = encoder.Encode(obs);
// 高频调用可复用缓冲区：encoder.Write(obs, buffer.data());
```

C++ 调用方需将旧的 `State::ObservationSize` / `WriteObservation` 迁移到 encoder。
最近动作编码使用独立的 `ActionEncoder`。
Python 使用 `state.observe(player)` 获取独立快照，再用 `encoder.encode(snapshot)` 编码。
`Env` 封装这一流程；`State` 直接导出 C++ 类型，不承担编码职责。
动作掩码通过 `snapshot.action_mask` 获取，状态字段通过 `state.current_player`、
`state.substep`、`state.done` 等属性读取。

## 规则规格与回归验证

[规则规格](docs/rules.md) 定义回合、动作合法性、终局、奖励和信息可见性的预期行为，
并记录与原始 JAX 实现的差异及验证范围。
`tests/fixtures/rules.json` 保存显式发牌和固定动作轨迹，
`tests/test_rules.py` 使用独立的坐标/BFS 模型逐步校验 C++ 的合法动作、奖励、
状态推进、邻接关系和玩家可见信息。测试自动加入 CTest，不需要 JAX。
固定轨迹与独立模型通过，不代表已证明与未经修改的 JAX 完全等价。

## 与参考实现的关系

动作编号与 JAX 一致。每轮依次查看一张牌、再查看一张牌、移动一张牌、翻开或放置一张提示。每轮开始时也可宣告结束。一张提示放到任何未锁定的牌上时会锁定该牌，提示正确性由奖励反映。用显式发牌可跨实现复现确定性的子步；C++ 的发牌随机数生成器与 JAX 不同。

C++ 通过四邻接连通分量检查走法和色组。原 JAX 实现用 `uint8` 矩阵幂计算可达性，计数溢出可能导致走法掩码与得分出现差异。C++ 仅枚举棋盘内的空位置。自动重置由调用方控制，便于在搜索中读取终局状态。动作特征支持实际执行的动作，SAD 的额外贪心动作编码由训练算法处理。

规则参考 [The Yokai Learning Environment](https://git.cai.simtech.uni-stuttgart.de/public-projects/Yokai_env)，该参考实现使用 Apache 2.0 许可证。

构建后，可在装有参考环境依赖的 Python 中运行 `python tests/compare_jax.py <参考仓库路径>`。脚本报告 JAX 原始 `uint8` 连通计算产生的动作掩码差异，并对照使用浮点路径计数的 JAX 版本验证同牌局的观测、动作掩码和奖励。

固定轨迹的上游对照可运行：

```sh
python tests/compare_jax_fixtures.py build/reference-yokai --output build/jax-fixtures.json
```

该脚本分别运行未修改的上游与仅修正连通性的版本，包含五种编码、两种记忆配置、
全部固定轨迹和终局掩码。原版掩码拒绝的动作会明确计数，后续重放仅用于诊断。
已完成的实验记录见 [JAX 对照结果](docs/jax-comparison.md)。

## IDE 类型提示

`yokai_learning_env/_yokai.pyi` 描述原生绑定，`__init__.pyi` 描述包级导出及 `Env`。
同时提供 `py.typed`，CMake 安装时会将类型文件一起安装。
VS Code/Pylance 可通过 `from yokai_learning_env import State, Env` 获取补全与类型信息。
编码数组标注包含 dtype；具体形状仍通过 encoder 的 `fields()` 查询。

原生声明由 pybind11-stubgen 3.0.0 生成，并补充了编码字典和玩家参数的类型。
重新生成可在构建完成后运行（输出为原始版本，需保留上述补充）：

```sh
python -m pybind11_stubgen yokai_learning_env._yokai -o build/generated-stubs --exit-code
```

需要先安装 `pybind11-stubgen` 并将完整包的父目录 `build/python` 加入 `PYTHONPATH`。
包级 `Env` 声明独立维护，生成工具不是普通构建的必需依赖。
