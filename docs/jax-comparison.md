# JAX 原版对照实验

实验日期：2026-12-04（America/Los_Angeles）。

## 来源与运行环境

- 参考仓库：[Yokai_env](https://git.cai.simtech.uni-stuttgart.de/public-projects/Yokai_env)。
- 提交：`7930c3041b01711c8a432c5161244f5ff7b3d682`，克隆位于 `build/reference-yokai`，工作区无修改。
- Windows x64，CPU，Python 3.13.5，JAX/JAXlib 0.6.2，Flax 0.10.6，Chex 0.1.89，Gymnasium 1.1.1，NumPy 2.1.3。
- 使用 `build/jax-venv` 隔离环境，并复用系统环境的 NumPy；不是上游完整训练环境。
- Flax 额外训练依赖 Orbax 的安装遇到 Windows 长路径问题，最后通过 `--no-deps` 安装 Flax。
  本次规则环境所需的 import 与实际运行已验证；不表示所有 Flax 训练功能可用。

为避免仓库顶层注册器加载 MuJoCo 等无关环境，`load_reference` 使用包路径壳，
直接导入原仓库的 Yokai、constants、spaces 和 MultiAgentEnv 文件。
此操作只改变导入路径，不修改这些文件或原版规则函数。

## 方法

1. 原版：直接实例化上游 `YokaiGrid9` / `YokaiGrid16`，不覆盖规则函数。
2. 修正版：仅通过子类覆盖 `_is_connected` / `_is_color_connected`，将连通性矩阵幂转为 float32。
3. C++：当前本地构建，使用同一显式牌色和提示。

固定轨迹以 `tests/fixtures/rules.json` 为输入，分别在原版和修正版重放。
显式发牌通过替换上游 reset 结果中的 colors、hints、belief_labels 和初始 num_clustered 注入；
初始 num_clustered 由各自版本自己的连通函数计算，不从 C++ 复制。

每一步核对当前玩家、子步、合法动作掩码、五种观测、两种历史可见性配置、
动作观测、共享奖励、行动者密集奖励、done、success 和终局连通颜色数。
使用 `step_env`，避免上游公共 `step` 的自动 reset 干扰终局比较。

原版掩码拒绝某固定动作时，记录后仍调用其 `step_env` 重放以定位差异。
因此包含这些动作的轨迹是诊断性重放，不是原版策略遵守合法掩码时可执行的轨迹。

## 结果

| 对照 | 固定案例 | 状态推进 | 非终局掩码不一致 | 终局掩码不一致 | 被上游掩码拒绝的重放动作 |
| --- | --- | --- | --- | --- | --- |
| 原版 JAX vs C++ | 17 | 198 | 32 | 42 | 7 |
| 仅修正连通性的 JAX vs C++ | 17 | 198 | 0 | 42 | 0 |

这里掩码不一致次数以“一个状态的一名玩家的一次掩码比较”为单位，不是不同动作位的总数。
42 次终局差异来自 17 个终局中所有玩家的掩码：C++ 全零，上游仍返回动作或 skip。
不忽略原始数据中的终局差异，仅将其作为已知差异分类。

在这些固定轨迹中，两种对照均未发现观测、动作观测、奖励或终局判定差异。
原版其中 7 个动作属于掩码拒绝后的强制重放，须按上述限制理解。
32 次非终局掩码差异在仅修正连通性后全部消失，支持数值连通性计算是这些差异来源的判断。
四条边界轨迹在修正版中也通过，但不能据此排除其他边界布局的问题。

另运行 `tests/compare_jax.py`，以 JAX seed=42 发牌、3 名玩家、历史牌色开启进行对照：

- 9 张牌完整对局：40 步，五种观测、掩码及奖励与修正版一致。
- 16 张牌完整对局：56 步，同上。
- 初始移动掩码中，原版与修正版的不同动作位：9 张为 0，16 张为 232。
- 此随机轨迹测试按脚本约定避开边界移动。

上游运行产生了 scatter dtype 转换 FutureWarning。结果适用于记录的依赖版本；
升级 JAX 后应重新运行，不能假设这些转换语义保持不变。

详细差异、案例和环境元数据保存在 [jax-comparison-results.json](jax-comparison-results.json)，
包含参考工作区状态及固定轨迹文件的 SHA-256。

## 重跑

保持当前 `build` 内依赖环境可用，在仓库根目录的 PowerShell 中：

```powershell
$env:PYTHONPATH="$PWD/build/python"
$env:JAX_PLATFORMS="cpu"
& ./build/jax-venv/Scripts/python.exe tests/compare_jax.py build/reference-yokai
& ./build/jax-venv/Scripts/python.exe tests/compare_jax_fixtures.py build/reference-yokai --output build/jax-fixtures.json
```

重新克隆时固定来源：

```sh
git clone https://git.cai.simtech.uni-stuttgart.de/public-projects/Yokai_env.git build/reference-yokai
git -C build/reference-yokai checkout 7930c3041b01711c8a432c5161244f5ff7b3d682
```

结论：本次覆盖范围内，C++ 与仅修正数值连通性的 JAX 一致，除已明确约定的终局掩码外。
C++ 与未经修改的 JAX 不是严格等价；本次也未对全部状态、随机种子或 JAX 版本作穷举验证。
