# Yokai Learning Environment

用于强化学习、蒙特卡洛树搜索和规划的 C++17 Yokai 模拟器。规则基于随任务提供的 JAX 研究环境，支持 9 张牌（9×9 棋盘）、16 张牌（10×10 棋盘）和 2–4 名玩家。接口参考 [Hanabi Learning Environment](https://github.com/google-deepmind/hanabi-learning-environment)，分别提供底层状态和面向训练的 Python 环境。

## 构建与验证

需要 C++17 编译器、CMake 3.12+ 和 Ninja。Windows 上请从 Visual Studio 的 x64 开发者命令行运行。Python 3.8+ 接口通过标准库 `ctypes` 载入动态库。

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release
cmake --build build-release
ctest --test-dir build-release --output-on-failure
```

运行 `build-release/yokai_rollout`（Windows 上为 `yokai_rollout.exe`）测量单线程 C++ 随机 rollout 吞吐量。基准包含发牌、稀疏合法动作生成和状态更新。若只使用 C++，配置时可加 `-DYOKAI_BUILD_PYTHON=OFF`。CMake 子项目可链接 `yokai::env`。

### 与 Python/JAX 比较吞吐量

构建 Release 后，用参考仓库的 Python 环境运行以下命令。Windows 上可执行文件的名称为 `build-release/yokai_rollout.exe`。

```sh
python tests/benchmark_jax.py <参考仓库路径> build-release/yokai_rollout
```

三条路径在 CPU 上重放相同的 3 人牌局和动作序列。每步执行状态推进，并为所有玩家生成 `graph` 观测和合法动作掩码。计时采用三轮中位数，发牌与动作选择在计时前完成。C++ 复用输出缓冲区，Python `ctypes` 走正常的对象返回接口。JAX 使用修正后的连通性计算，合并 JIT 编译并在每步等待输出就绪，首次执行耗时单独列出。JAX 批处理吞吐量按批内环境步数合计，默认批量为 8，可通过 `--batch-size` 调整。

## Python 训练

从仓库根目录运行。使用其他构建目录时，将环境变量 `YOKAI_NATIVE_LIBRARY` 指向生成的动态库。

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
- 支持 `graph`、`graph_global`、`graph_featurised`、`linear` 和 `image`。特征按行优先存放在 `int16` 缓冲区中。若使用 NumPy，可通过 `np.ctypeslib.as_array(obs["node_features"]).reshape(env.observation_shapes["node_features"])` 创建零拷贝视图。
- `reward` 是共享的稀疏奖励。 `info.dense_reward` 属于 `info.actor`，包括首次查看、连通色组变化和提示正确性。 `info.success` 反映色组是否全部连通，可能在终局前变为真。训练策略输入可只使用观测和动作掩码。

## C++ 规划

`state.ToString()` 会生成包含隐藏牌色的纯文本棋盘，适合调试。Python 用 `print(env.state)` 查看同一视图。

用 `state.LegalActions(player)` 可直接取得 `std::vector<int>`。需要复用缓冲区的搜索代码也可以传入自己的数组。

```cpp
#include <array>
#include "yokai/yokai.h"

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

## 与参考实现的关系

动作编号与 JAX 一致。每轮依次查看一张牌、再查看一张牌、移动一张牌、翻开或放置一张提示。每轮开始时也可宣告结束。一张提示放到任何未锁定的牌上时会锁定该牌，提示正确性由奖励反映。用显式发牌可跨实现复现确定性的子步；C++ 的发牌随机数生成器与 JAX 不同。

C++ 通过四邻接连通分量检查走法和色组。原 JAX 实现用 `uint8` 矩阵幂计算可达性，计数溢出可能导致走法掩码与得分出现差异。C++ 仅枚举棋盘内的空位置。自动重置由调用方控制，便于在搜索中读取终局状态。动作特征支持实际执行的动作，SAD 的额外贪心动作编码由训练算法处理。

规则参考 [The Yokai Learning Environment](https://git.cai.simtech.uni-stuttgart.de/public-projects/Yokai_env)，该参考实现使用 Apache 2.0 许可证。

构建后，可在装有参考环境依赖的 Python 中运行 `python tests/compare_jax.py <参考仓库路径>`。脚本报告 JAX 原始 `uint8` 连通计算产生的动作掩码差异，并对照使用浮点路径计数的 JAX 版本验证同牌局的观测、动作掩码和奖励。
