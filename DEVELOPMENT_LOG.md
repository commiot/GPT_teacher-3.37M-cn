# 开发日志

## 会话 1（2026-11-30）— 配置用 GPU 进行训练：环境验证

**用户请求**：配置用 GPU 进行训练（范围确认为"仅验证环境"，不改代码）。

**步骤与改动文件**：
- 环境检查：NVIDIA RTX A4500 Laptop GPU 16GB，驱动 596.72（CUDA 13.2）。
- `pyproject.toml`（用户已有的未提交改动）：Windows 下 torch 改走 PyTorch 官方 cu124 索引，本次未动。
- `uv.lock`：`uv run` 检测到新索引后自动重新锁定，新增 `torch 2.6.0+cu124 (sys_platform == 'win32')` 条目；首次创建 `.venv` 并下载 2.4GB。
- 新建 `DEVELOPMENT_LOG.md`、`WORK_STATE.md`（AGENTS.md 要求，此前不存在）。
- 未改动任何 `.py` 文件。

**验证方式与结果**：
- `torch.cuda.is_available()` → True；`torch.version.cuda` → 12.4；`torch.cuda.get_device_name(0)` → NVIDIA RTX A4500 Laptop GPU；16GB 显存，matmul 正常落在 `cuda:0`。
- GPU 冒烟训练 `uv run python -m train.train --device cuda --max_steps 20 --no-acceptance`（需 `PYTHONUTF8=1`）→ `设备: cuda`，20 步 3.5s，loss 6.60→6.53，checkpoint 正常保存。
- 冒烟产物 `train/checkpoints/` 已删除（原本不存在、已 gitignore），避免 20 步半成品被误用。

**有意保留或未做的决策**：
- 发现 Windows 管道/重定向输出下，`print()` 中的 emoji（🚀🍎🖥️）及 ✓ ✗ ⚠ 无法用 GBK 编码：`train/train.py:95` 在选完 GPU 后即抛 `UnicodeEncodeError`。真实控制台（PEP 528 UTF-8 API）不受影响，仅 IDE Run 窗口、`> log`、CI 等管道场景触发。按"不改代码"范围未处理，已向用户报告并提供选项（`PYTHONUTF8=1` 环境变量 / 去除 print 中的 emoji）。
- `distill/` 模块（`train.py`、`data.py`、`infer.py`、`scripts/eval_ood.py`）写死 `mps if available else cpu`，本机会落到 CPU；用户选择不修改。
- 未跑完整 5000 步训练与验收测试，冒烟 20 步足以验证 GPU 路径。

## 会话 2（2026-12-03）— 解答 train.py 功能说明

**用户请求**：说明 `train.py` 实现了什么功能（纯问答，不改代码）。

**步骤与改动文件**：
- 读取 `WORK_STATE.md`（STATUS=COMPLETE，直接处理新需求）。
- 通读仓库内三个同名文件 `train/train.py`、`decision/train.py`、`distill/train.py`，按模块说明各自流程。
- 未改动任何 `.py` 文件；仅追加本条日志并更新 `WORK_STATE.md` 的 `LAST_UPDATED`。

**验证方式与结果**：
- 静态阅读源码得出结论，未运行训练；与 `WORK_STATE.md` 记录的冒烟结果（`train/train.py` 20 步 GPU 跑通）一致。

**有意保留或未做的决策**：
- 用户未指明是哪个 `train.py`，三个文件一并说明，以 `train/train.py` 为主。
- 仅文字提醒、未改动：`distill/train.py` 672 行、`train/train.py` 的 `train()` 约 250 行，超出 AGENTS.md 的单文件 500 行 / 单函数 50 行上限；`decision/train.py` 早停路径直接 `return`，不写 `train_metrics.json`。

## 会话 3（2026-12-03）— 诊断 notebook 导入 build_tokenizer 报错

**用户请求**：`train/notebooks/tutorial.ipynb` 执行 `from core.build_tokenizer import build_tokenizer` 报 ImportError，问原因。

**步骤与改动文件**：
- 阅读 `core/build_tokenizer.py`（仅导出 `build` / `main`）、`train/notebooks/tutorial.ipynb`、`core/tokenizer.py`、`core/infer.py`、`core/visualize.py`、`core/evaluate.py`。
- `git log` / `git show` / `git grep` 追溯：`f48c680^` 的旧版 `src/build_tokenizer.py` 即已命名为 `build`；旧 notebook 写的就是 `from src.build_tokenizer import build_tokenizer`，`f48c680` 仅机械替换 `src.` → `core.` 并移动目录。
- 对比工作区与 HEAD 的 notebook：23 个 cell 源码完全一致，差异仅为运行后保存的输出。
- 读取 `train/tokenizer.json` 词表规模（770）。
- 未改动任何 `.py` / `.ipynb` 文件；仅追加本条日志。

**验证方式与结果**：
- 纯静态诊断（源码 + git 历史），未运行 notebook。
- 结论：函数名不匹配（实为 `build`）+ 路径过期（`tokenizer/tokenizer.json` → `train/tokenizer.json`，缺失时 `load_tokenizer` 静默回退 ByteTokenizer）；同一 notebook 第 5/6/7 节也引用了不存在的 `core.train`、`core.evaluate.load_model`。

**有意保留或未做的决策**：
- 用户只问原因，未修改 notebook；已给出修正后的 cell 与其余过期单元格清单，待用户确认是否更新。

## 会话 4（2026-12-03）— 诊断 notebook 构建分词器 FileNotFoundError

**用户请求**：按会话 3 的修正 cell 运行后报 `FileNotFoundError: train/data/train.jsonl`，仍失败。

**步骤与改动文件**：
- 核对仓库根目录：`train/tokenizer.json`、`train/data/train.jsonl` 均存在。
- 查看 `.venv/Lib/site-packages`：`gpt-teacher` 以 editable 方式安装（`__editable__.gpt_teacher-3.1.0.pth`），任何工作目录都能 `import core`。
- 在 `train/notebooks` 目录下用 `.venv` 解释器复现：两个相对路径均 `exists → False`，而 `import core.build_tokenizer` 成功。
- 写临时脚本验证修复（先 `os.chdir` 到仓库根目录再跑该 cell），通过后已删除脚本。
- 未改动任何仓库文件（notebook 由用户自行修改）；仅追加本条日志。

**验证方式与结果**：
- 临时脚本从 `train/notebooks` 启动（`PYTHONUTF8=1`）→ `分词器已存在`、`词表大小: 770 (HfTokenizer)`，退出码 0。
- 结论：文件都在，问题是 notebook 内核的工作目录不是仓库根目录；editable 安装让 `import core` 照常成功，掩盖了这一点。

**有意保留或未做的决策**：
- 修复方式选在 notebook 首个 cell 里 `os.chdir` 到仓库根目录（由 `core.__file__` 推导），不依赖编辑器设置；未修改 notebook，待用户确认。
- 会话 3 的修正漏掉了工作目录这一层。

## 会话 5（2026-12-03）— 诊断 notebook 导入 load_model 报错

**用户请求**：notebook 第 6 节 `from core.evaluate import load_model, run_test` 报 ImportError，问原因。

**步骤与改动文件**：
- 阅读 `core/evaluate.py`（仅 `run_test` / `main`）、`core/infer.py`（`load_model_and_tokenizer`、`generate`）。
- `git show f48c680^:src/evaluate.py` 确认旧版确有 `load_model`，重构时被统一为 `core.infer.load_model_and_tokenizer`。
- 确认 `train/checkpoints/best.pt` 存在（2026-12-01 训练）。
- 写临时脚本（含工作目录修正 + 第 6/7 节修正 cell）从 `train/notebooks` 运行验证，通过后已删除。
- 未改动任何仓库文件；仅追加本条日志。

**验证方式与结果**：
- 临时脚本（`PYTHONUTF8=1`）：`run_test` → 6/6 通过（100%），`generate(...)` 正常返回，退出码 0；无分词器指纹不一致告警。

**有意保留或未做的决策**：
- 第 7 节 `ask()` 改为复用第 6 节已加载的 `model/tok/device`，不再每次提问都重新加载 checkpoint；保留原有的 checkpoint 存在性检查。
- 未修改 notebook，待用户确认。
