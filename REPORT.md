# 验收报告：同批多方案试算 API（在既有单步训练 API 之上）

日期：2026-12-08　工作区：`/workspace`（git 分支 `main`，初始提交 `c1c1482`；本任务改动尚未提交）

本次在既有“藏品图文检索双塔单步训练 API”上新增一个**不改训练状态的批次试算接口**。
既有接口的目标定义、分块内核、固定初值与 SGD 语义全部沿用，未做修改（除把请求校验
抽成共享函数）。

## 1. 需求逐条落实

| 需求 | 落实情况 |
|---|---|
| 说明的藏品号拿不准时，先看几种改法能否用于训练、会怎样改变梯度 | `POST /v1/train/trial`（`app/main.py`、`app/schemas.py:BatchTrialRequest/TrialScheme`、`app/tower.py:TrainingState.trial_schemes`）。只读地计算每套方案的可训练性、双向损失与两塔梯度，不训练 |
| 接收带藏品号的图文特征和多套改号方案 | 请求体含 `image_features/image_ids/text_features/text_ids` 与 `schemes`；每个方案是 `{"name", "text_id_by_row"}`，键为说明侧 0 基行号 |
| 每套按说明行号填新藏品号，空方案保留原号 | `trial_schemes` 逐方案构造 `corrected_text_ids`：未列出的行取原号，`{}` 为空方案；`schemes` 省略或 `[]` 等价于一个空方案（名为 `scheme-0`）。行号越界在 pydantic 校验阶段 422 |
| 按每套方案全部更正后的编号找正例 | 先全部更正，再调用既有 `build_positive_index_lists`（`str()` 归一，数字/字符串藏品号同号）重建笛卡尔正例表 |
| 若有样本缺同号配对，列出图文两侧所有缺配对的行号，其余方案照算 | 该方案 `trainable=false`、`reason="MISSING_POSITIVE"`、`error.missing_pairs.image` 与 `.text` 同时列出全部缺配对行（`index` + `artifact_id`）；`trial_schemes` 用 `continue` 跳过该方案、继续循环，其余方案照常返回损失/梯度。样例可见 `swap-rows-3-4-away` 报出 3 行（图 2、3，文 0），另外两套照算 |
| 可训练方案返回沿用现有目标算出的双向损失和两塔梯度 | 直接复用 `ChunkedBidirLoss.apply`（目标逐行未变），返回 `loss`、`loss_image_to_text`、`loss_text_to_image`、`image_tower.weight_grad`(4×6)、`text_tower.weight_grad`(4×5) |
| 整次试算共用同一步的两塔权重 | 一次调用只在锁内取一次权重快照：`weights_used` 回显；所有方案用同一个 `image_proj.weight`/`text_proj.weight` 计算，期间无写入 |
| 试算本身保持训练权重和步号原样 | 梯度用 `torch.autograd.grad(loss, (w_img, w_txt))` 取得，不写 `.grad`；不执行 SGD；`step_count` 不变；`training_state_unchanged: true`。实测权重逐字节不变、`.grad` 保持 `None`、下一训练步仍按 `step_count+1` 编号 |
| 沿用 CPU float64 和 score_cap，限额为 1 也须算完 | 张量显式 `dtype=float64, device="cpu"`；每方案前向/反向都走既有 `iter_tiles`，`score_cap>=1`；`cap=1`（48 个单分数块）实测与整批重算一致 |
| 回报实际计算的成对点积分数总数 | 每套可训练方案：前向 materialise 全部 `M·N` 个点积分数一次，精确反向按同一分块重算 `M·N` 个一次 → `scored_forward_pair_count=M·N`、`scored_backward_pair_count=M·N`、`scored_dot_product_count=2·M·N`；缺配对方案为 0。顶层为可训练方案之和（样例 2×96=192） |
| 小样例逐方案对照 PyTorch 整批重算，双向损失和两塔梯度最大绝对差 ≤1e-6 | `scripts/trial_check.py`（TestClient）与 `scripts/trial_check_live.py`（真实 HTTP）：每套可训练方案用独立全 M×N 矩阵 + autograd 重算；实测损失 2.22e-16、图塔梯度 2.78e-17、文塔梯度 2.78e-17 |
| Docker Compose 启动 | 沿用既有 `Dockerfile`/`docker-compose.yml`，未改动；新增接口随 `COPY app` 进入镜像。本机无 Docker CLI，替代验证见余项 |
| 附同批试算说明互换编号和缺配对的 API 请求 | `samples/trial_request.json`：`keep-original`（空方案）、`swap-row-0-and-3`（行 0/3 互换 A↔B）、`swap-rows-3-4-away`（行 0→未知 ART-D、行 3–4 B→C，造成图文两侧缺配对）；`samples/curl_demo.sh` 新增试算演示（cap=2 与 cap=1）；`samples/README.md` 有表 |
| 对照改动自测，写明实现内容、实测结果和余项 | 本报告；`run_checks.sh` 现为 5 步（pytest → 整批对照 → 逐方案试算对照 → 起 uvicorn → 两个 live 检查），实测输出 `ALL CHECKS PASSED` |

## 2. 实现内容（改动清单）

```
app/schemas.py            共享 _check_rows_and_widths；新增 TrialScheme / BatchTrialRequest
                          （dict[int, ArtifactId] 行号映射、行号范围校验、score_cap>=1）
app/tower.py              TrainingState.trial_schemes：锁内一次权重快照 → 逐方案更正编号 →
                          正例重建 → 缺配对方案双侧明细并跳过 → 可训练方案 ChunkedBidirLoss
                          前向 + torch.autograd.grad 取梯度 → 汇总实际点积分数数
app/main.py               新增 POST /v1/train/trial 路由；根路径 endpoints 列表同步；
                          维度/非有限值/错误 422 与训练步同口径
scripts/gen_samples.py    生成第三份样例 samples/trial_request.json（纯 stdlib、确定性）
scripts/trial_check.py    进程内 TestClient 逐方案整批对照 + 缺配对明细 + 状态不变 + 分数口径
scripts/trial_check_live.py  真实 HTTP 版本（cap=1/2/8）
tests/test_trial_api.py   12 项端到端测试
samples/curl_demo.sh      新增试算演示段（含元素级点积分数计数）
samples/README.md、README.md  文档
run_checks.sh             增加试算对照与 live 试算检查（4 步 → 5 步）
```

既有文件 `samples/cross_block_request.json`、`samples/missing_positive_request.json` 经
`gen_samples.py` 重新生成后与改动前**逐字节一致**（`cmp` 校验通过）。既有测试全部保留并通过。

### 2.1 关键语义细节

- **“缺配对行号两侧都列”**：缺失检测对图侧（哪张图没有同号说明）与文侧（哪条说明没有
  同号图片）分别独立检查，合并到一个 `missing_pairs` 对象里；行号是该侧在请求中的
  **0 基下标**，附带 `side`/`artifact_id`/`reason`。这与训练步 422 的 `details` 同源。
- **空方案**：不给任何更正时就是把原记录原样跑一遍双向目标（样例损失与训练步在固定
  初值下完全相同：`1.1284753073977711`）。
- **当前权重而非固定初值**：试算在进程内当前训练权重上算。为证明这一点，对照脚本先做
  一次 lr=0.3 的真实 SGD 步（图塔权重最大变化 0.023392），再以 `/v1/state` 的权重做
  参考重算，并核对响应 `weights_used` 与请求后状态一致。
- **不改 `.grad`**：`torch.autograd.grad` 不向 `parameter.grad` 累加；实测试算前后两个
  参数 `.grad` 均为 `None`，随后的训练步行为不变。
- **数字藏品号**：方案值可为 `1001` 或 `"1001"`，统一 `str()`，与既有兼容语义一致。

## 3. 实测记录（本机 CPU）

环境：Linux x86_64，Python 3.11.2，PyTorch **2.5.1+cpu**（float64），FastAPI 0.115.6，
Pydantic 2.10.4，pytest 8.3.4，httpx 0.28.1，requests 2.32.3，jq 1.6，curl。
（系统 Python 无 pip、无 Docker；在 `/tmp/pipenv` 建虚拟环境安装上述依赖，torch CPU
wheel 从官方 CPU 源下载。）

### 3.1 全套测试

```
PYTHONPATH=/workspace /tmp/pipenv/bin/python -m pytest tests -q
68 passed, 1 warning in 4.26s
```

其中既有 56 项（内核随机对照 5 形状 × 7 cap、cap=1 大批次、分块性质、训练步端到端）
全部保留通过；新增 `tests/test_trial_api.py` 12 项：

1. cap ∈ {1,2,3,8,48} 下逐方案整批对照（损失、双向分项、两塔梯度 ≤1e-6，正例数一致）；
2. 试算使用**当前权重**而非固定初值，且之后训练步编号为 2；
3. 空方案 = 按原记录；省略 `schemes` 等价于一个空方案（`scheme-0`），损失相同；
4. `corrections` 逐行报告原名/新名/是否改动，未列出行保留原号；
5. 全部方案都缺配对时：`trainable_scheme_count=0`、`scored_dot_product_count=0`；
6. 数字编号（`1001` 与 `"1001"` 同号）；
7. 校验：行号越界/负数、`score_cap=0`、特征宽度不符（422 `FEATURE_DIM_MISMATCH`）、行数不符；
8. 试算不留下参数 `.grad`，随后训练步正常。

### 3.2 逐方案整批对照（任务硬性指标）

`scripts/trial_check.py`：先 lr=0.3 训练一步把权重移出固定初值，再对
`samples/trial_request.json` 的 3 套方案在 cap ∈ {1,2,3,5,8,48} 逐方案与独立全矩阵
PyTorch 重算比较：

| 方案 | 参考损失（当前权重） | 正例 | 结果 |
|---|---:|---:|---|
| `keep-original` | 1.096769810957 | 16 | 可训练，对照通过 |
| `swap-row-0-and-3` | 1.083816679753 | 16 | 可训练，对照通过 |
| `swap-rows-3-4-away` | — | — | 跳过，报出图 2/3（ART-B）+ 文 0（ART-D） |

**所有 cap、所有可训练方案的最差最大绝对差：损失 2.22e-16、`loss_image_to_text`
2.22e-16、`loss_text_to_image` 0、图塔梯度 2.78e-17、文塔梯度 2.78e-17（阈值 1e-6）。**
另校验：状态前后权重逐字节相同、`step_count` 1→1、参数 `.grad` 为 `None`、下一训练步
为 idx 2、`scored_dot_product_count=192`。

同一批在**固定初值**（重置后）下的试算损失：`keep-original=1.1284753073977711`、
`swap-row-0-and-3=1.1029224959843504`（与训练步在同一初值、同一 cap 下逐位一致），说明
“空方案”与训练步目标完全相同。

### 3.3 真实 HTTP 服务（uvicorn，容器 CMD 同款命令）

`run_checks.sh` 实际起 `uvicorn app.main:app --host 127.0.0.1 --port 8000`，两个 live
检查结果：

- 既有 `live_check.py`：`LIVE CHECK RESULT: ALL CHECKS PASSED`（cap=1/2/8 对照差
  ~1e-16/1e-17；缺正例 422 退回权重/步数不变；SGD 公式差 ≤3.5e-18）——**未回归**。
- 新增 `trial_check_live.py`：`LIVE TRIAL CHECK RESULT: ALL CHECKS PASSED`
  - cap=1：两套可训练方案 `d_loss` 2.22e-16 / 0，`d_g_img` ≤1.39e-17，`d_g_txt` ≤2.78e-17；
  - cap=2、cap=8 同样量级；
  - 缺配对方案三次都准确报出 `('image',2,'ART-B')`、`('image',3,'ART-B')`、`('text',0,'ART-D')`；
  - 每次试算后 `weights` 与 `step_count` 不变；随后训练步编号为 2（试算不消耗步号）。
- `samples/curl_demo.sh` 试算段实测：cap=2 时两套方案 `loss` 分别为
  `1.1284753073977711` / `1.1029224959843504`，`tile_count` 24；cap=1 时 `tile_count` 48、
  损失值不变；`scored_dot_product_count=192`；跳过的方案 `loss=null` 且
  `missing_image_rows`/`missing_text_rows` 齐全。

### 3.4 改动自检（除测试外的静态核对）

- `git show HEAD:<sample>` 与重新生成的 `cross_block_request.json`、
  `missing_positive_request.json` `cmp` 逐字节一致；
- 全部 Python 文件 `py_compile`、`bash -n run_checks.sh samples/curl_demo.sh` 通过；
- `docker-compose.yml` 未改，服务仍以 `COPY app` 打包新接口（此前已 PyYAML 解析通过）。

## 4. 余项 / 限制（如实说明）

1. **本沙箱没有 Docker CLI/守护进程**（`docker: command not found`，无 docker socket，
   无 sudo），因此仍未实际执行 `docker compose up --build`。替代验证：compose/Dockerfile
   未改动且此前已静态校验；容器 `CMD` 正是本次实测通过全部 HTTP 核验的 uvicorn 命令；
   依赖版本与本机一致。有 Docker 的机器执行
   `docker compose up --build && bash samples/curl_demo.sh` 即可复现。
2. **成对点积分数的口径**是“实际计算”而不是“同时驻留”：每个可训练方案前向算一遍
   `M·N`、反向重算一遍 `M·N`，合计 `2·M·N`；`cap` 只决定分块尺寸，不改变总数。若评审
   期望只数前向（或只数“唯一的点积”），字段名/数值可按同一约定调整（`scored_forward_
   pair_count` 与 `scored_backward_pair_count` 已分别给出，便于核对）。缺配对方案因
   不进入前向/反向，计 0。
3. **只改说明侧编号**：按需求“按说明行号填新藏品号”，方案只对文本侧改号；图侧编号
   一批内固定。若需要同时试改图侧，需要新增字段（未实现）。
4. **试算在当前权重快照上的语义**：响应里的 `weights_used` 是本次调用时的权重；并发
   训练时靠同一把 `RLock` 串行化，但试算不阻塞后续训练步的编号推进（它本就不推进）。
5. 维度仍由服务级环境变量固定（默认 6/5/4），与样例一致；改维度需重启并自备对应样例。
6. 依赖装在 `/tmp/pipenv`（沙箱临时环境），仓库只含 `requirements.txt`；按约定未执行
   `git commit`。

## 5. 一键复现

```bash
# 有 Docker：任务要求的启动方式
docker compose up --build
bash samples/curl_demo.sh
BASE_URL=http://localhost:8000 python scripts/live_check.py
BASE_URL=http://localhost:8000 python scripts/trial_check_live.py

# 本机：完整自检（pytest + 两份整批对照 + 两个 live 检查）
python -m pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
bash run_checks.sh            # 或 PY=/path/to/venv/bin/python bash run_checks.sh
```
