# NeuroTato

面向《土豆兄弟》（Brotato）的**接口化强化学习训练框架**与**零依赖 Godot 3.5 自动战斗 Mod**。

- **训练期（Teacher）**：通过 Godot 3.5 原生 TCP 二进制锁步协议直接提取游戏场景树内的实体状态，在 PyTorch 中多进程并发训练 `Entity-Attention` 强化学习策略（无需视觉采集、零 Sim-to-Real 误差）。
- **部署期（Student Mod）**：将大模型蒸馏为轻量 MLP，权重导出为 `policy.bin`，通过纯 GDScript 前向推理器打包为标准 ModLoader 6.x `.zip`——玩家订阅后**无需 Python 环境**，战斗中按 `F8` 一键切换 AI 接管与手操。

> **合规声明**：本仓库不包含任何原版《土豆兄弟》的代码、场景或美术资产。本地训练需使用你合法拥有的正版游戏解包工程，且 `.gitignore` 已默认隔离原版目录。

---

## 快速开始

### 1. 环境准备

1. 安装 Python 3.10+ 及 PyTorch（建议 CUDA 版），然后以可编辑模式挂载本仓库：
   ```bash
   pip install -e . --no-build-isolation
   ```
2. 使用 [GDRETools](https://github.com/bruvzg/gdsdecomp) 解包你本地正版游戏目录下的 `Brotato.pck` 至 `D:\path\to\brotato_src`。
3. 准备对应版本的 **Godot 3.5.x（GodotSteam）** 可执行文件。
4. 将本仓库的 Mod 目录软链接到解包工程（不污染原版目录）：
   ```powershell
   .\scripts\link_mod.ps1 -BrotatoSrcDir "D:\path\to\brotato_src"
   ```
5. 首次接入前，请对照你本地解包版本的 `main.gd`、`player.gd`、`singletons/run_data.gd` 核对 `extensions/main_ext.gd` 与 `extensions/player_ext.gd` 的父类路径和方法签名。

### 2. 联调与吞吐压测

```bash
# 协议与网络离线自检
python -m rl.protocol
python -m rl.models.entity_attention
python -m rl.models.student_mlp

# 实机验收：波次 1 → 升级/商店 → 波次 2 → 升级/商店 → 波次 3，再跑单波模式
python tests/test_multi_wave.py --godot-exe "D:\path\to\Godot_v3.6.3-stable_win64.exe" --project-dir "D:\path\to\brotato_src"

# 单进程 Gymnasium 规范校验 + 3 次连续 Reset
python tests/test_bridge.py --godot-exe "D:\path\to\Godot_v3.5.exe" --project-dir "D:\path\to\brotato_src" --check-env

# 8 进程无头压测真实 SPS
python tests/test_bridge.py --godot-exe "D:\path\to\Godot_v3.5.exe" --project-dir "D:\path\to\brotato_src" --workers 8 --steps 300
```

### 3. 启动 PPO 训练与回放

```bash
# 多进程无头训练（默认 8 并行，TensorBoard 日志输出至 runs/）
python -m rl.train_ppo --godot-exe "D:\path\to\Godot_v3.5.exe" --project-dir "D:\path\to\brotato_src"

# 实时监控曲线
tensorboard --logdir runs

# 带窗口加载检查点肉眼观察 AI 走位
python -m rl.train_ppo --godot-exe "D:\path\to\Godot_v3.5.exe" --project-dir "D:\path\to\brotato_src" --eval-checkpoint checkpoints/<run>/best.pt
```

默认 PPO 配置从第 1 波开始完整单人对局。战斗收集的材料可以在商店购买武器和道具，所得装备和属性会带到后续波次。对局在死亡或完成第 20 波时结束。需要训练单波时将配置中的 `env.multi_wave` 设为 `false`，也可以通过 `BrotatoEnv.reset(options={"multi_wave": False})` 临时切换。

Python 环境默认使用 `SynergyShopPolicy`。可用 `BrotatoEnv(multi_wave=True, shop_policy=...)` 注入其他策略，例如 `NeuralShopPolicy`。过关时的 `info["shop_decisions"]` 包含每次决策的 `(ShopState, ShopAction)`。把记录传给 `rl.shop.training.shop_episode_loss(policy, decisions)`，再用 PyTorch 优化器更新策略，即可离线模仿商店决策。后续可将战斗优势作为 `advantages` 传入，在同一对局中更新商店策略和战斗策略。使用优势时，记录应来自当前商店策略的采样，并排除环境强制执行的动作。

TCP 客户端可在 RESET 可选区域字符串之后追加 `00 01` 字节来启用完整对局。非终局的清波 STATE 仍为 1,892 字节，随后发送 SHOP_STATE（操作码 12、版本号、UTF-8 JSON）。客户端用 SHOP_ACTION（操作码 13、版本号、动作号、槽位号，各占一字节）回应。以 SHOP_STATE 的 `actions` 作为合法动作列表。进入下一波后恢复接收 STATE 和发送 STEP。

### 4. 策略蒸馏、导出权重与打 Mod

```bash
# 1. 从训练好的 Teacher 采集轨迹并蒸馏为轻量 StudentMLP
python -m rl.distill \
  --teacher-ckpt checkpoints/<run>/best.pt \
  --godot-exe "D:\path\to\Godot_v3.5.exe" \
  --project-dir "D:\path\to\brotato_src" \
  --through-wave 5 \
  --save-dataset checkpoints/teacher_rollouts.npz \
  --output checkpoints/student_best.pt

# 2. 导出二进制权重 policy.bin（并自动校验与 PyTorch 数值一致性）
python -m rl.export_weights --student-ckpt checkpoints/student_best.pt

# 3. 打包为标准 ModLoader 6.x zip（输出至 dist/）
python scripts/pack_mod.py
```

### 局内使用（Mod 模式）

1. 将生成的 `dist/Author-NeuroTato-v0.1.0.zip` 放入游戏的 Mod 目录（或通过 Steam 创意工坊订阅）。
2. 正常启动《土豆兄弟》，进入战斗后按 `F8` 即可随时开关 AI 自动走位。如果游戏原本用 `F8` 打开错误报告，Mod 会把错误报告快捷键改为 `F7`。
3. 按 `F9` 可随时开关单人波间自动操作。启用后，Mod 会处理宝箱、选择升级、购买武器和道具，按需刷新或锁定商店商品，最后自动按 Go 进入下一波。和 `F8` 一起启用即可连续自动游玩。

---

### 落地前的全链路冒烟测试（还没训练也能跑）

全部 5 轮文件放好后，执行下面 3 条命令即可在本地把 **Student → 二进制导出校验 → Mod `.zip` 打包** 整条链路跑通：

```bash
python -m rl.models.student_mlp
python -m rl.export_weights --dummy
python scripts/pack_mod.py
```
