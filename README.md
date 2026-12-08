# 藏品图文检索双塔 · 单步训练 + 批次试算 API

FastAPI + PyTorch（CPU / float64）实现的图文检索双塔训练接口。一件藏品
可有多张照片、多份说明；**所有藏品号相同的图文组合都是正例**（多对多笛卡尔）。
单步训练接口返回本步损失与两塔线性投影的参数梯度，并用这组梯度对两个塔**一起做
一次 SGD 更新**。支持调用方设置同时保留的成对分数上限 `score_cap`，前向与反向都按
限额分块算完（`cap=1`、甚至放不下一行也正确）。任何样本缺正例则**整步退回**，权重不变。

另提供**批次试算接口** `POST /v1/train/trial`：说明的藏品号拿不准时，可以一次提交
同一批图文特征与多套“按说明行号改正藏品号”的方案，在不改动训练权重和步号的前提下，
看每套方案是否可训练、会得到多大的双向损失与两塔梯度。单套方案缺同号配对时列出
**图文两侧全部缺配对的行号**，其余方案照算。

## 目录

```
app/
  config.py          环境变量配置（维度、固定种子、lr、默认 cap）
  schemas.py        请求体 pydantic 模型与校验（训练步 + 批次试算）
  chunked_loss.py   分块有界的双向 softmax 损失 + 自定义 autograd Function
  tower.py           固定初值双塔、TrainingState（锁、SGD、整步退回、非变更试算）
  main.py            FastAPI 路由
scripts/
  gen_samples.py        生成 samples/ 下确定性样例（stdlib）
  align_check.py        小样例整批对照：真实 API vs 独立全矩阵参考（≤1e-6）
  trial_check.py        逐方案试算对照：真实 API vs 独立整批重算（≤1e-6）
  live_check.py         对运行中的 HTTP 服务做对照 + 退回 + SGD 断言
  trial_check_live.py   对运行中的 HTTP 服务做逐方案试算对照 + 状态不变断言
  run_checks.sh 在上层仓库根目录
tests/               pytest：内核随机对照/分块性质 + 训练步/试算端到端
samples/
  cross_block_request.json      正例跨块样例（6 图 × 8 文，cap=2）
  missing_positive_request.json 缺正例退回样例
  trial_request.json            同批试算：互换编号 + 缺配对方案（cap=2）
  curl_demo.sh                  curl + jq 全流程演示
  README.md                     样例结构说明
Dockerfile
docker-compose.yml
requirements.txt
run_checks.sh
REPORT.md            本次实现/测试结果/余项（实测数据）
```

## 损失定义（与任务逐条对应）

设图塔投影 `P = X W_imgᵀ`（M×D）、文塔投影 `Q = Y W_txtᵀ`（N×D），相似度
`S = P Qᵀ` 为点积。`PosT(i)` 是与第 i 张图同藏品号的全部文本，`PosI(j)` 对称。

```
L_i2t = mean_i [ -log( Σ_{j∈PosT(i)} exp(s_ij) / Σ_{j=0..N-1} exp(s_ij) ) ]
      = mean_i [ log Σ_j exp(s_ij) − log Σ_{j∈PosT(i)} exp(s_ij) ]
L_t2i = mean_j [ log Σ_i exp(s_ij) − log Σ_{i∈PosI(j)} exp(s_ij) ]
L     = 0.5 · (L_i2t + L_t2i)
```

即两个方向都对**全批候选**做 softmax，逐条取“正例概率之和”的负对数，两侧各求均值，
再等权合并。梯度由自定义 `torch.autograd.Function` 的精确解析反向给出，再经
`F.linear` 链式法则落到两个 `nn.Linear.weight`（形状 `(D, in_dim)`）。

## 成对分数限额 `score_cap`

`score_cap` 是“同一时刻内存中保留的成对分数元素数”上限（请求体字段，`>=1`）。
`chunked_loss.iter_tiles` 把 M×N 矩阵切成互不重叠的矩形块，每块元素数
`r·c ≤ cap`：

- `cap >= N`：每块跨全部列、含若干整行（`r_block = cap // N`）；
- `cap < N`（放不下一行）：每行切成宽度 `cap` 的 `1×cap` 段。

前向在每个块上做稳定的在线 log-sum-exp 合并（行/列全局归一化常数与正例常数都只
保留 O(M+N) 标量累加器）；反向**逐块重算分数**，按块计算 `dL/dS` 并分块累加
`grad_P`、`grad_Q`，因此全程不会出现完整 M×N 分数矩阵或梯度矩阵，`cap=1` 时每个
块只有一个分数，前向反向均能算完。

## 固定初值与状态语义

- 两个无偏置线性投影用确定性 CPU 生成器
  `torch.Generator().manual_seed(FIXED_INIT_SEED=20241208)` 生成
  `N(0, INIT_SCALE=0.1)` 的 float64 矩阵：图塔 `(EMBED_DIM=4, IMAGE_FEATURE_DIM=6)`、
  文塔 `(4, TEXT_FEATURE_DIM=5)`。每次进程启动 / `POST /v1/reset` 都回到同一组权重；
  `GET /v1/initial-weights` 可取出该固定初值供外部参考实现对齐。
- 每次成功调用：前向→反向→取两塔 `.grad`（响应返回）→**用这组梯度**执行
  `W_img ← W_img − lr·g_img`、`W_txt ← W_txt − lr·g_txt`（一起更新，锁串行化）。
  `lr` 取请求体 `learning_rate`，缺省为环境变量 `LEARNING_RATE=0.05`；传 `0` 只算
  梯度不改权重（便于对照）。响应还返回 `weights_after_update`。
- 缺正例（或维度不符/非有限值）在任何权重与梯度状态改动之前校验并拒绝：
  `422 {"error":{"code":"MISSING_POSITIVE", ..., "details":[...]}}`，权重与步数不变；
  下一次合法调用仍从原权重训练。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（CPU/float64/torch 版本） |
| GET | `/v1/config` | 当前维度、种子、lr、默认 cap |
| GET | `/v1/state` | 步数与**当前**两塔权重 |
| GET | `/v1/initial-weights` | 固定初始权重（对齐基准） |
| POST | `/v1/reset` | 恢复固定初值、步数清零 |
| POST | `/v1/train/step` | 单步训练（核心接口） |
| POST | `/v1/train/trial` | 同批多方案试算（只算不改，试算梯度） |
| GET | `/docs` | Swagger UI |

`POST /v1/train/step` 请求体：

```json
{
  "image_features": [[0.1, ... 共 6 维], "..."],
  "image_ids": ["ART-A", "ART-A", "ART-B", "ART-B", "ART-C", "ART-C"],
  "text_features": [[... 共 5 维], "..."],
  "text_ids": ["ART-A","ART-A","ART-A","ART-B","ART-B","ART-C","ART-C","ART-C"],
  "score_cap": 2,
  "learning_rate": 0.05
}
```

响应关键字段：`loss`、`loss_image_to_text`、`loss_text_to_image`、
`image_tower.weight_grad`（4×6）、`text_tower.weight_grad`（4×5）、
`tile_count`、`batch.positive_pair_count`、`sgd_applied`、
`weights_after_update`。

### 批次试算 `POST /v1/train/trial`

用途：校对员对某些说明的藏品号拿不准时，先在同一批图文上试几种改法，看哪些能用于
训练、各自的损失和梯度会怎样，再决定真正训练哪一套。**整次试算共用一个当前训练
权重快照**（不是固定初值）；试算前后**训练权重、参数 `.grad`、步号完全不变**。

请求体 = 训练步的四个字段 + `score_cap` + `schemes`：

```json
{
  "image_features": [[...6 维], "..."],          // M=6
  "image_ids": ["ART-A","ART-A","ART-B","ART-B","ART-C","ART-C"],
  "text_features": [[...5 维], "..."],           // N=8
  "text_ids": ["ART-A","ART-A","ART-A","ART-B","ART-B","ART-C","ART-C","ART-C"],
  "score_cap": 2,
  "schemes": [
    {"name": "keep-original",     "text_id_by_row": {}},
    {"name": "swap-row-0-and-3",  "text_id_by_row": {"0": "ART-B", "3": "ART-A"}},
    {"name": "swap-rows-3-4-away","text_id_by_row": {"0": "ART-D", "3": "ART-C", "4": "ART-C"}}
  ]
}
```

- `text_id_by_row` 的键是**说明（文本）侧的 0 基行号**，值是该行改正后的藏品号
  （字符串或数字，按 `str()` 归一）；**未列出的行保留原号**；`{}` 即“空方案 = 按原
  记录算”。`schemes` 省略或为空等价于一个空方案。行号越界在请求校验阶段返回 422。
- 每套方案先按**全部更正后的编号**重建正例表（图文同号笛卡尔），再判定可训练性。
- **缺配对方案**：`trainable=false`、`reason="MISSING_POSITIVE"`，`error.missing_pairs`
  下**同时**给出 `image` 与 `text` 两侧所有缺配对行（`index` + `artifact_id`）；
  该方案 `loss`/梯度为 `null`、不消耗分数。其余方案继续算，不受影响。
- **可训练方案**：返回 `loss`、`loss_image_to_text`、`loss_text_to_image`、
  `image_tower.weight_grad`（4×6）、`text_tower.weight_grad`（4×5）、
  `positive_pair_count`、`tile_count`、`pair_count`、`scored_forward_pair_count`、
  `scored_backward_pair_count`、`scored_dot_product_count`，以及 `corrections`
  （逐行列出原名/新名/是否改动）。损失与梯度沿用训练步的同一目标定义与同一分块内核。
- 响应顶层：`step_count`（未变的步号）、`training_state_unchanged: true`、
  `weights_used`（本次共用权重快照）、`scheme_count` / `trainable_scheme_count` /
  `skipped_scheme_count`、`batch`、`scored_forward_pair_count` /
  `scored_backward_pair_count` / `scored_dot_product_count`。
- `score_cap` 与训练步同义且 `>=1`；**限额为 1 也须算完**（每块一个点积）。
- 回报的成对点积分数总数是**实际计算**的口径：每套可训练方案前向materialise 全部
  `M·N` 个点积分数一次，精确反向按同一分块重算同样 `M·N` 个一次，故 `cap` 只改变
  分块形状、不改变总数（每方案 `2·M·N`）；缺配对方案一个都不算。顶层
  `scored_dot_product_count` 为全部可训练方案之和（样例：2 套 × 96 = 192）。

## 启动方式

### Docker Compose（任务要求的启动方式）

```bash
docker compose up --build          # http://localhost:8000
bash samples/curl_demo.sh          # 正例跨块 + cap=1 + 退回 + 同批试算演示
BASE_URL=http://localhost:8000 python scripts/live_check.py
BASE_URL=http://localhost:8000 python scripts/trial_check_live.py
```

构建默认从官方源装 CPU 版 torch；网络慢时可用构建参数/环境变量换镜像：

```bash
TORCH_INDEX_URL=https://mirrors.aliyun.com/pytorch-wheels/cpu \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  docker compose up --build
```

可通过环境变量覆盖维度与超参：`HOST_PORT`、`IMAGE_FEATURE_DIM`、`TEXT_FEATURE_DIM`、
`EMBED_DIM`、`LEARNING_RATE`、`FIXED_INIT_SEED`、`INIT_SCALE`、`DEFAULT_SCORE_CAP`。
注意：样例与对照脚本按默认 6/5/4 维度生成；改维度后请重新生成/自备对应维度样例。

### 本地直接运行（无 Docker）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 一键核验

```bash
bash run_checks.sh                 # pytest + 整批对照 + 逐方案试算对照 + 起 uvicorn 跑两个 live 检查
# 若 python3 没装依赖： PY=/path/to/venv/bin/python bash run_checks.sh
```

## 验证结论（摘要，完整实测见 REPORT.md）

- `pytest tests/`：**68 passed**（含 5 种形状 × 7 种 cap 的内核随机对照、cap=1 大批次、
  分块不超限额且恰好覆盖全矩阵、API 对齐、图/文双侧退回、SGD、校验、reset、数字藏品号兼容；
  以及试算 12 项：逐方案整批对照、当前权重口径、空方案、缺配对双侧行号、全跳过、数字编号、校验、不改 `.grad`）。
- 小样例整批对照（cap = 1,2,3,4,5,6,7,8,9,16,48）：损失最大绝对差
  **4.44e-16**，图塔梯度 **1.39e-17**，文塔梯度 **2.78e-17**，均 ≪ 1e-6。
- 同批试算逐方案对照（3 套方案 × cap = 1,2,3,5,8,48）：损失差 **2.22e-16**，
  两塔梯度差 **2.78e-17**；试算前后权重/步号逐字节不变、参数 `.grad` 保持 `None`。
- 真实 HTTP 服务 `live_check.py`：cap=1/2/8 对照同样 ~1e-16/1e-17；缺正例返回
  422 `MISSING_POSITIVE` 且权重/步数不变；SGD 后权重与 `W0 − lr·g` 差 ≤ 3.5e-18。
  `trial_check_live.py`：试算同上精度，缺配对方案两支行号都列出，试算不消耗步号。
- 24×20 随机大批次 cap=1（480 个单分数块）对照全矩阵：差 ≤ 1.0e-17。
