# Blasphemous Local Friend

本地运行的《Blasphemous 2》AI 文化解说伴侣（P0）。目标不是“什么都能说”，而是**说得对、有出处、不打扰、宁可不说**。

P0 只做：手动触发 → 截图 → 视觉观察 → 关键词检索人工知识库 → 规则判断 → 必要时生成一句有引用的中文解说。输出只到控制台和本地 JSONL 日志；没有 TTS、悬浮窗、自动监听或云端调用。

> **当前状态（2026-12-26）**
>
> - P0 代码和离线单元测试已完成：107 个测试通过，均在离线环境运行（真实模型相关行为用假客户端测试）。
> - 已用本机 5 张《Blasphemous 2》实机截图跑通真实层 0→层 1：5/5 返回合法感知 JSON，全部判为 `exploration`；单张视觉阶段约 5.0–12.0 秒（含模型加载）。
> - 视觉层已按实测从 `qwen3-vl:8b` 切到 `qwen3.5:4b`：本机 `qwen3-vl:8b` 是 thinking 变体、关不掉思考（600 token 空响应；2000 token 跑 154 秒仍未写完 JSON）。详见“已知问题与限制”。
> - **5 条种子知识库条目已写入并经用户确认**，真实完整链路已跑通：5/5 感知合法且判为 `exploration`，4 条 `speak` 均引用各自条目（文本已改成“容易让人联想到”等比较语气），1 条因本轮视觉层未识别人形支撑而按规则 `no_kb_match` 沉默。评估报告：5 次触发、4 次解说、1 次沉默；总耗时平均约 6.50 秒，P95 约 7.08 秒。**10 分钟实时试玩还没做。**
> - 做实时验收前需要在 Windows 上打开并保持 Ollama 运行（本工具不会替你启动它）。

## 架构

```text
手动触发（--image / F8 热键 / 控制台 Enter）
  │
  ▼
[层 0] 前台窗口检查（实时）→ 截图 / 读取图片 → 可选像素差分、保存截图
  │
  ▼
[层 1] qwen3.5:4b（也具备视觉能力）→ 固定 JSON Schema → 严格校验（坏 JSON 最多重试 1 次）
  │        失败 → 空观察 → silence(perception_failed)，不崩
  ▼
场景闸门：默认只允许 exploration
  │
  ▼
[检索] 只对知识库 visual_cues 做中文归一化子串匹配 → top-k
  │
  ▼
[规则闸门] 分数 ≥ min_score、与第二名分差 ≥ min_margin、条目置信度足够、
  │          本进程没说过、冷却时间已过；任何一项不满足直接沉默，不调用 LLM
  ▼
缓存命中？──是──▶ 输出缓存里的、已经校验过的 speak 结果
  │否
  ▼
[层 2] qwen3.5:4b → JSON → 校验结构 + 引用必须来自本次候选 → speak 或 silence
  │
  ▼
[层 3] 控制台 + data/logs/YYYY-MM-DD.jsonl（每段耗时都写入）
```

关键分离：

- **VLM 不猜文化归属**。它只描述可见外观；可选的 `cultural_hint` 只保留为低置信线索，P0 不用于检索、闸门或解说。
- **文化知识只来自人工条目**。每条必须有人工来源；没有可靠条目时沉默。
- **规则先于 LLM**。只有规则确定“说”才调用推理模型；模型仍可返回 `silence`。
- **引用校验只解决“id 合法且来自候选”**；语义上每句是否被引用条目支撑无法自动证明，需要按 README 的人工标注流程复核。

## 快速开始

### 1. 环境

- Windows，Python 3.12（本机验证版本 3.12.10）。
- 一个运行中的本地 Ollama，以及 `qwen3.5:4b`（视觉与推理当前都用它；`qwen3:8b` 可作推理备选）。原定的 `qwen3-vl:8b` 在本机无法关闭思考，见“已知问题与限制”。
- 依赖见 [requirements.txt](requirements.txt)。本机已装并验证：ollama 0.6.5、Pillow 13.0.0、numpy 2.5.5、mss 10.2.0、PyYAML 6.0.5、keyboard 0.13.5。

以下命令都在项目根目录执行。

项目虚拟环境创建和安装依赖的命令（如果 `.venv` 已存在可跳过）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> 如果 PyCharm 提示 “解释器不可用 / 无法刷新”，在 Python Interpreter 设置里重新选择 `.venv\Scripts\python.exe` 或刷新解释器即可，这不是依赖损坏。
>
> 如果安装时卡在 pip，本机确认过是网络/TLS 握手问题，换网络后再装；先运行 `pip check` 和下面的 import 检查：

```powershell
.\.venv\Scripts\python.exe -c "import ollama, PIL, numpy, mss, yaml, keyboard; print('deps ok')"
```

### 2. 启动 Ollama 和游戏

1. 在 Windows 上正常打开 Ollama，确认 `ollama list` 能看到 `qwen3.5:4b`。
2. 通过 Steam 启动《Blasphemous 2》，在游戏显示设置里选择**无边框窗口/窗口化全屏**，避免独占全屏导致截图发黑。
3. 默认通过标题包含 `Blasphemous` 的窗口判断游戏是否在前台。如果标题不同，改 [config.yaml](config.yaml) 的 `capture.game_window_title`。
4. 建议用 Windows Terminal 运行命令，中文编码更稳。

### 3. 离线跑一张截图

```powershell
.\.venv\Scripts\python.exe main.py --image "D:\path\to\shot.png"
```

它会打印层 1 感知 JSON、检索候选和最终决策 JSON，并写入 `data/logs/YYYY-MM-DD.jsonl`。离线模式只跳过前台检查，场景、检索、已说过、冷却等规则仍然生效。每张图独立运行即可。

### 4. 实时手动触发

```powershell
.\.venv\Scripts\python.exe main.py --duration 600
```

- 默认 `trigger.mode: auto`：尝试注册 `F8` 全局热键；注册失败自动回退到控制台触发。
- 热键模式：先让游戏窗口在前台，再按 `F8`。前台不是游戏时不截图，直接记 `game_not_foreground`。
- 控制台回退：在终端按 Enter，随后 5 秒内切回游戏；延迟结束后再次检查游戏在前台才截图。每次触发都要重新切回终端按 Enter，所以只作为权限受限时的降级方式。
- 持续 0 秒表示一直运行到 Ctrl+C。
- `--trigger hotkey` 强制只用热键，注册失败会报错退出；`--trigger console` 直接使用控制台方式。

### 5. 评估日志

```powershell
.\.venv\Scripts\python.exe evaluate.py --date 2026-12-25
.\.venv\Scripts\python.exe evaluate.py --all
```

报告默认写到 `data/reports/<date>.md` 或 `data/reports/all.md`，包含触发次数、speak/silence、沉默原因、引用条目、各阶段平均/P95 延迟和人工标注情况。

人工标注按 `log_id` 写入 `data/reviews.jsonl`，每行一个 JSON：

```json
{"log_id": "abc123", "verdict": "correct", "note": "来源与图像都对应"}
```

`verdict` 取 `correct`、`wrong`、`unsure`。重新运行评估脚本后，报告会关联标注；没有标注的条目显示为“待标注”。

## 配置说明（[config.yaml](config.yaml)）

所有路径都是相对配置文件所在目录解析的，不依赖当前工作目录，代码里没有写死盘符。

| 配置段 | 作用与默认值 |
|---|---|
| `project` | 项目名和日志 schema 版本。 |
| `paths` | 知识库、日志、截图、缓存、报告、人工标注的路径。 |
| `ollama.base_url` | 默认 `http://127.0.0.1:11434`；代码会拒绝非本机回环地址。 |
| `ollama.request_timeout_s` | 单次本地模型请求超时，默认 180 秒。 |
| `perception` | 视觉模型、`keep_alive`、`think`、温度、上下文/生成 token 上限、重试次数、图片最长边、图片格式/质量。 |
| `reasoning` | 推理模型及同类参数。默认 `max_attempts: 1`，避免在游戏中拖延。 |
| `knowledge` | `top_k=3`、`min_score=2`、`min_margin=1`、`min_entry_confidence=0.6`。 |
| `speech` | 默认只允许 `exploration`；全局冷却默认 60 秒。 |
| `capture` | `monitor`（1=主屏，0=所有屏幕）、`region`（`[x,y,w,h]` 或 null）、是否保存截图、变化阈值、游戏窗口标题。 |
| `trigger` | `auto/hotkey/console`、热键名、控制台延迟秒数。 |
| `cache` | 缓存接口开关，默认关闭；P0 不做预生成。 |
| `logging` | 是否保存模型原始输出及截断长度。 |

关于显存：当前视觉和推理默认都用 `qwen3.5:4b`（约 3.3 GB），只驻留一个模型，比原计划的 `qwen3-vl:8b`（约 6.2 GB）+ `qwen3.5:4b` 更省显存。实测 5 张图的视觉阶段约 5–12 秒/张（含加载）；P0 不承诺 3 秒内开口。

`notable_change` 仍保留在感知 JSON 中，但单帧无法可靠判断变化，通常为 `null`；实时模式另有独立的像素差分 `frame_change_score`，P0 只记录、不参与是否说话。

## 知识库

知识库格式、字段规则和来源政策见 [knowledge_base/README.md](knowledge_base/README.md)；新增条目可从 [knowledge_base/_template.md](knowledge_base/_template.md) 开始。

要点：

- 每条一个 Markdown 文件，front matter 字段：`id`、`title`、`area`、`landmark`、`visual_cues`、`game_context`、`cultural_reference`、`commentary_points`、`sources`、`confidence`。
- 至少一个可定位来源；URL 要实际打开核对，记录 `accessed`；没有核验过的内容不写。
- 没有官方来源的游戏灵感，只写“视觉母题与……相近”，不写“官方设定就是……”。
- 当前检索是 `visual_cues` 的子串匹配；作者需要写具体、可见、至少 2 个字的中文线索。
- **5 条种子条目已写入并经用户确认**：圣维吉利亚的塞维利亚天际线、崇高圣殿的哥特式石构、万母之母的科尔多瓦红白拱券、圣壤之下的人形柱祭坛、荆棘声林的圣周尖顶帽。条目列表见 [knowledge_base/README.md](knowledge_base/README.md)。

## 日志与数据

每次触发（包括失败和沉默）都会追加一行到 `data/logs/YYYY-MM-DD.jsonl`，主要字段：

- `log_id`、`timestamp`、`mode`、`trigger`、`image_path`、`foreground`、`frame_change_score`
- `perception`（ok、attempts、error、observation、raw）
- `retrieval`（query、candidates）
- `gate`（allowed、reason）
- `reasoning`（called、ok、error_code、error、attempts、raw）
- `decision`（action、text、cited_entry_ids、confidence、reason、origin）
- `timings_ms`：`capture`、`perception`、`perception_load`、`perception_infer`、`retrieval`、`reasoning`、`reasoning_load`、`reasoning_infer`、`output`、`total`
- `warnings`、`error`

`origin` 是 `policy`、`llm` 或 `cache`。P0 的“已说过”和冷却只在当前进程内有效，重启后清空。

隐私边界：

- 截图、日志、缓存只保存在本地 `data/`，该目录已加入 `.gitignore`。
- 截图在实时模式下默认保存到 `data/screenshots/`，可用 `capture.save_screenshots: false` 关闭。
- 日志可能包含模型原始输出、当前前台窗口标题和图片路径；如果不想保留，可把 `logging.save_raw` 设为 false。
- 不录音、不接云端、不传播游戏素材；仅个人使用。日志和截图不要提交到公开仓库。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

当前结果：**107 个测试，全部离线通过**。测试覆盖配置校验、图片读取/变化检测/窗口标题匹配、感知 schema、两个 Ollama 客户端的重试与降级、KB 加载/检索、真实 5 条 KB 的加载与 5 个区域检索、闸门规则、引用校验、缓存、JSONL、流水线、评估报告和触发模式解析。测试使用 `.test-tmp/`（已 gitignore）而不是系统临时目录。

## 项目结构

```text
config.yaml            全部可调参数
main.py                CLI、离线/实时触发、热键与控制台回退
evaluate.py            日志汇总 → Markdown 报告
config.py              配置加载和校验
models.py              共享数据结构
pipeline.py            截图→感知→检索→闸门→推理→输出的编排
capture/               实时截图、图片读取、变化分数、前台窗口检查
perception/            层 1 prompt、JSON Schema、校验、Ollama 客户端
knowledge/             知识库加载和关键词检索
reasoning/             层 2 prompt、规则闸门、引用校验、客户端、缓存接口
output/                控制台输出、JSONL 日志
knowledge_base/        5 条已确认的人工条目、说明和模板
tests/                 离线 unittest
data/                  运行时日志、截图、缓存、报告（gitignored）
```

## 实测记录（2026-12-26）

5 张实机截图的区域对应为：圣维吉利亚、崇高圣殿、万母之母、圣壤之下、荆棘声林。用 `qwen3.5:4b` 跑完整链路（最后一步收紧了推理提示，禁止把类比写成“典型/高度吻合”）后：

- 5/5 `perception.ok = true`，`attempts = 1`，`scene_type = exploration`。
- 4 次 `speak`：圣维吉利亚、崇高圣殿、万母之母、荆棘声林，均引用了正确条目；1 次 `no_kb_match` 沉默：圣壤之下本轮视觉层没有识别人形支撑，按规则不强行说。
- 平均延迟：视觉阶段 4.95 秒、推理阶段 1.92 秒、触发到输出 6.50 秒；P95 分别为 5.16、2.03、7.08 秒。评估报告在 `data/reports/2026-12-26.md`。
- 对照：`qwen3-vl:8b` 在同一张图上用 600 token 跑两次仍只有 thinking、没有 content，总耗时 134.6 秒；单独 2000 token 的实验耗时 154.0 秒，仍是 `done_reason=length`、JSON 未写完。

## 已知问题与限制

- **视觉模型已偏离原计划**：原计划用 `qwen3-vl:8b`，但本机该标签是 thinking 变体，`think=false` 和 `/no_think` 都无法阻止它思考；2000 token 的调用耗时 154 秒仍未完成 JSON。经确认改用同样具备视觉能力、且 `think=false` 生效的 `qwen3.5:4b`。若以后换回 `qwen3-vl:8b`，需要先确认它能否关闭思考，并大幅提高 token 预算。
- **真实推理仅在这 5 张图上验证**：4 条生成结果引用了正确条目，1 条本轮安全沉默；语义真实性尚未由你人工标注（评估报告目前是“未标注”），更多场景仍可能误判或漏检。
- **模型描述有随机性**：同一张图的 `key_elements` 会在不同调用间变化；例如圣壤之下这次视觉层把人形支撑描述成“树根或岩石”，条目就不会命中，系统选择沉默。目前靠多个线索和保守阈值缓解，仍需更多截图验证。
- **真实热键还没在游戏里验证**：`keyboard` 可能因权限、管理员窗口或其它程序失败；默认 `auto` 会回退控制台，但控制台方式要切回终端按 Enter。
- **检索是保守的关键词子串匹配**：同义表达、否定、OCR 文本都可能漏检；分差不足时选择沉默。P1 再评估同义词/OCR/向量方案。
- **自动触发未做**：P0 只做手动触发；变化分数只记录，不参与触发。
- **没有跨重启的已说过状态**；缓存接口默认关闭，也没有预生成命令。
- **语义引用真实性需要人工审阅**：程序只校验引用 id 和候选集合；不能替代你判断“这句话是否真有来源支持”。
- **IDE 解释器提示**：依赖装在 `.venv` 里，终端和代码可用；如果 PyCharm 仍提示解释器不可用，刷新或重选 `.venv\Scripts\python.exe`。
- 项目根目录里可能残留 `pip-*`、`tmp*`、`.tmp`、`.test-tmp` 临时目录。它们不是项目代码，可删除；已在 `.gitignore` 中忽略。

## 下一步（P1 候选）

1. **自动触发**：游戏前台、低频抓帧（如 1 fps）、ROI 变化阈值、冷却与连续帧稳定；规则仍然先于 LLM。
2. **跨重启状态与预生成缓存**：持久化已说过条目，预生成 5 条地标的高质量解说并在触发时优先命中缓存。
3. **检索增强**：补 OCR/关键词同义词、条目覆盖率检查，再评估小规模向量检索；任何增强都保持“没有来源就沉默”。
4. 采集真实冷/热加载和 P95 数据，比较 `qwen3.5:4b` 与 `qwen3:8b`，再决定默认推理模型。
5. 评估通过后再讨论 TTS、悬浮层等 P2 体验。

## P0 明确不做

自动持续监听、TTS、透明悬浮层、向量检索、多游戏支持、Web 界面、情绪复盘、跨重启状态、预生成缓存命令、任何云端 API。

## 当前待完成

1. 在游戏中做一次 10 分钟实时手动触发验收，目标至少 3 条有信息量的解说；热键不可用则走控制台回退。
2. 对已生成的 4 条解说做人工复核，把结论按 `log_id` 写入 `data/reviews.jsonl`；评估报告会显示“正确/错误/不确定”。
3. 如果设定集能确认官方灵感，可补充 `game_context` 的来源；目前所有条目都只写视觉母题类比，不写“官方设定就是……”。

## License

本项目代码与文档采用 [MIT License](LICENSE)（Copyright (c) 2026 saruncUWU）。

《Blasphemous 2》及其游戏素材、文化资料的版权归各自权利人所有；本仓库不包含游戏截图、运行日志或设定集扫描件，MIT 许可不覆盖这些第三方作品。
