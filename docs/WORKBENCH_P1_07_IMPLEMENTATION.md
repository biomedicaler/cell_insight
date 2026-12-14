# P1-07：Configuration Service、Presets 与 Diff

日期：2026-12-11。依据：[实施顺序 P1-07](WORKBENCH_ARCHITECTURE.md#115-p1-06-至-p1-08配置输入与-preflight)、[P1-06 共享字段规格](WORKBENCH_P1_06_IMPLEMENTATION.md)。

本轮实现后端配置协议：读取 Schema、显式解析与验证、YAML 导入导出、不可变 Preset 副本，以及 authored / resolved 配置差异。训练参数合法性继续由 `src.utils.config.resolve_config` 判定；未改动 `src/` 业务代码、默认参数、Pipeline、训练循环或 CLI 入口，也未安装依赖、创建前端、启动训练或监听网络服务。

**状态：P1-07 已实现，完整 Workbench 回归 404 / 404 通过。** 当前应用启用既有 Task Management 后挂载配置路由，health stage 为 `P1-07`，就绪时 `training_configuration=true`；`training_execution` 与 `training_preflight` 仍为 false。默认只读 foundation 仍为 P1-01，不挂载配置路由。尚未进入 P1-08，未宣称 G2 完成。

## 1. 实现与文件

| 文件 | 职责 |
| --- | --- |
| [configuration/service.py](../workbench/configuration/service.py) | Schema / helper / Preset / Diff 编排，校验版本，区分模板与快照导出；不新增训练规则表 |
| [configuration/resolution.py](../workbench/configuration/resolution.py) | 调用既有 resolver，保留 authored 与 overrides，生成 canonical 输入、resolved 值、来源与结构化诊断 |
| [configuration/helper.py](../workbench/configuration/helper.py) | 固定命令、短时隐藏子进程、容量与截止时间、stdin/stdout JSON 协议；不启动训练 Worker |
| [configuration/revision.py](../workbench/configuration/revision.py) | 对明确列出的配置源码计算 SHA-256，拒绝已加载代码与磁盘修订不一致的继续解析 |
| [configuration/presets.py](../workbench/configuration/presets.py) | 工作区内不可变 YAML 副本，独立 metadata、摘要验证、原子发布、分页读取 |
| [configuration/diff.py](../workbench/configuration/diff.py) | 纯 JSON 比较，保留值、类型、来源与上下文差异，不读取当前配置规则 |
| [api/configurations.py](../workbench/api/configurations.py) | 请求外壳、HTTP 路由、错误映射；不重写训练参数 Pydantic 模型 |
| [app.py](../workbench/app.py) | 在既有 opt-in 应用中挂载配置服务，复用 session / origin / host 与 readiness 门禁 |
| [run_workbench_tests.py](../tests/run_workbench_tests.py) | 独立回归入口增加 P1-07 配置测试集合 |

本轮新增的配置测试分别为 `test_configuration_resolution.py`、`test_configuration_presets.py`、`test_configuration_diff.py`、`test_configuration_service.py`；`test_task_app.py` 和 `test_supervisor.py` 同步更新启用应用的阶段及能力断言。前一阶段形成的 `config_spec.py`、Schema Exporter 与 UI Metadata 继续复用；这些模块的既有实现不等于本轮新增的业务代码变更。

## 2. 配置数据与解析边界

调用关系为 `HTTP DTO → ConfigurationService → ConfigurationResolver 短进程 → resolve_document → src.utils.config.resolve_config`。请求只接受所选模型、模式、当前 `schema_hash`、一种 authored 输入及显式 overrides。输入可为 JSON mapping、YAML 文本或本机 Preset ID；三者互斥，不接受客户端文件路径、任意命令、Python 模块或环境变量覆盖参数。

现有优先级仍为 `代码 defaults < 一份 authored YAML / mapping < 显式 overrides`。Preset 取出的 YAML 是这份 authored 输入，没有增加第四层配置合并。Overrides 使用现有 `parse_overrides` 的别名和父子路径冲突规则，再以独立参数进入 resolver；不能先预合并后调用 resolver，否则会丢失 full resume 与差分 LR 对显式覆盖的判断。

| 返回表示 | 含义与使用方式 |
| --- | --- |
| `authored` / `overrides` | 用户原始输入值，保留可编辑内容；不把未知字段静默剪掉 |
| `canonical_overrides` | 经过现有 alias / overlap 规则处理的显式覆盖 |
| `canonical_authored` | 别名转为规范字段并合入显式 overrides；保留 `${...}`、null、false、0、空列表；不补代码默认值或派生值 |
| `canonical_literal` | 规范字段及变量展开后的显式值，用于解释实际解析；不是模板保存源 |
| `resolved_config` | 既有 resolver 的最终字典；包含默认值、规范化设备/路径与派生值 |
| `provenance` | JSON Pointer 到 source / normalized / derived / managed 的映射；当前 source 为 defaults / authored / override，当前 helper 不产生 managed 输出 |
| `config_digest` | `resolved_config` 的有序、紧凑、有限 JSON UTF-8 SHA-256，与既有 Worker digest 契约一致 |
| `input_provenance` | 输入形态、原 YAML 字节或原 JSON 摘要、overrides 摘要与项目根基准；不是完整环境快照 |

动态表单仍消费后端 Schema。Schema 的 literal 字段约束作用于变量展开和别名规范化之后；原始 `${...}` 或旧 alias 输入必须经过 Python 解析，浏览器不得把未展开模板的基础 Schema 拒绝作为最终结论。

用户切换模型时，服务保留旧模型配置并使用新模型规则重新验证。例如将含 `model.depths` 的 UNet authored 配置切换为 Cellpose，会报告 `/model/depths`，原字段仍留在返回的可编辑输入中。服务不通过自动删除字段伪造有效配置。无法安全规范化的别名冲突继续保留原输入，但不提供误导性的 canonical authored diff。

### 2.1 结构化错误

`resolve` / `validate` 对已正确接收但训练配置无效的输入返回 `valid=false`；保存和导出要求 `valid=true`，否则返回 422，且不写 Preset。共享 `FieldSpec` 可定位类型、范围和未知直接子字段，路径使用 JSON Pointer，并正确转义动态键里的 `/` 与 `~`。含字面点号的未知 key 不冒充嵌套字段。

复杂交叉规则、未解析变量、冲突别名等仍可能是表单级错误，`path=""`、`diagnostics_complete=false`。可返回 `candidate_related_rules` 作为检查提示，但不通过解析异常字符串猜测精确 rule ID，也不承诺一次列出所有错误。`validate` 保留验证范围与完整性标记，省略完整 resolved / authored 字典。

解析成功的 `validation_scope=configuration_only`。配置中的文件是否存在、权重能否加载、CSV 内容、GPU 资源、模型能否构建及 forward 是否可运行，均未因此获得通过结论。

### 2.2 Schema 与代码修订

Service 提供的 `pipeline_revision` 是配置边界源码指纹，覆盖十二个固定文件：`src/utils/config.py`、`config_spec.py`、`defaults.py`，以及 Workbench 的 `schema.py`、`ui_metadata.py`、`resolution.py`、`helper.py`、`revision.py`、`service.py`、`presets.py`、`diff.py`、`api/configurations.py`。摘要包括每个相对文件名和文件内容，不依赖 Git，也不是整个 Pipeline 或环境的版本归档。

Schema hash 包含该 revision。请求携带旧 Schema hash 时在启动 helper 前返回 409 `SCHEMA_CHANGED`。API 已加载源码与磁盘不一致、helper 源码不一致或解析期间发生变化时返回 409 `CONFIGURATION_CODE_CHANGED`，要求重启后端并重新取得 Schema，不能把新磁盘 hash 贴在旧进程结果上。旧 Preset 可以用当前 Schema 显式重新解析，并通过 `PRESET_SCHEMA_CHANGED` 提示来源契约变化；没有宣称自动重建当年的运行环境。

## 3. 短辅助进程

helper 固定执行当前 Python 的 `-B -m workbench.configuration.helper`，工作目录固定为源码根，`shell=False`、`close_fds=True`；Windows 使用 `CREATE_NO_WINDOW`。HTTP 不能决定 argv、工作目录、超时时间或子进程环境。父端默认最多两个 helper、20 秒请求截止时间，超时由 `subprocess.run` 终止并回收直接子进程；helper 另有 60 秒进程内 watchdog，限制 API 父进程异常消失后的存活时间。

这不是训练 Worker，也不获取 GPU 调度锁、不创建 Task / Run、不构造模型、不调用 forward 或训练循环。自动 `device=None` 保留现有 resolver 在短进程中通过 `torch.cuda.is_available()` 选择设备的语义；它与 P1-08 的 Resource / Environment Preflight 不同。显式 CPU 的解析与 Schema 导出不需要该自动设备探测。

stdin 请求上限 512 KiB，stdout 响应上限 4 MiB；JSON 限制有限值、字符串 key、深度与节点数，拒绝 YAML 循环、时间对象和不支持的值。父端响应限额在 `subprocess.run` 捕获 stdout 后检查，stdout / stderr 仍由其缓冲；这不是 OS 级进程内存硬限制。协议错误与异常返回安全错误码，不把 stderr、堆栈或意外异常文本送回 HTTP。Schema 导出自身仍是纯 Python 数据导出，不启动 helper；用户显式 resolve / validate / export / save / 当前输入 diff 才进入解析路径。

60 秒 watchdog 的验证使用受控 timer / exit spy，没有真实等待 60 秒或在本阶段重复 G0 父进程生命周期矩阵。它是短 helper 的截止时间保障，不能替代训练 Worker 的既有 Windows Job / PID / GPU 互斥验证。

## 4. 模板、Preset 与完整快照

`export(kind="template")` 和 Preset 保存只使用 `canonical_authored`。默认整体移除 `checkpoint.load_checkpoint`，通过 `omitted_paths` 明确列出；调用者可显式选择 `include_resume=true`。模板不会从 resolved 结果抄入自动设备、未显式设置的输出目录、encoder/decoder LR、scheduler 派生值或运行目录。

用户明确填写的本地路径、模型预训练权重设置、显式设备与普通训练参数仍按 authored 值保留；绝对路径增加 `LOCAL_PATH_REQUIRES_PREFLIGHT` 提示。这不等于该文件已存在或可移植。当前没有 Workbench 托管输出注入；服务已为带 `source=workbench-managed` 的受信投影保留剥离边界。

`export(kind="snapshot")` 则明确导出完整 `resolved_config`。响应的 `config_digest` 始终标明 `digest_scope=resolved_config`，不是 template YAML 字节摘要。两种输出有不同用途，不能把完整快照当成自动清理过的复用模板。

### 4.1 不可变存储协议

每次保存生成新 UUID，返回 metadata 的 `id`；`version=1`，HTTP 不接受覆盖版本参数。由已有 Preset 保存副本时，metadata 的 `source_preset_id` 记录来源，保存前验证来源副本真实存在且内容完整。名称相同不代表覆盖；没有修改、删除或“最新版本指针” API。

```text
<workspace>/presets/
  <new UUID>/
    v1.yaml
    metadata.json
  .pending-<UUID>-<attempt UUID>/    # 未发布写入，读接口不展示
```

`v1.yaml` 只包含训练配置；名称、描述、模型、模式、Schema / revision、来源 ID、UTC 时间、YAML 字节摘要与 authored JSON 摘要放在独立 metadata。模板重新序列化为 YAML，保留配置值与变量文本语义，不保留原 YAML 的注释、排版或 key 顺序。写入先进入同父目录 staging，两个文件均使用 exclusive create、flush / fsync，然后用 `os.rename` 发布整个目录。Windows 目的地已存在时拒绝发布，不改写旧副本。普通失败仅清理核验归属的当前 staging 和两个明确文件；不会递归删除未知目录。进程崩溃遗留的 `.pending-*` 不显示，也不会在读取时被自动清理。

构造、list 和 get 不创建目录；只有保存才写工作区。读写均使用 `WorkspacePaths` 拒绝 junction / reparse 穿透，客户端不能指定存储路径。读取检查 regular file、大小、读取期间身份变化、UUID、metadata 格式、YAML 重复 key、YAML 字节摘要及解析后 authored 摘要。损坏的已发布副本明确报错，不伪装成不存在或默默从当前列表页消失。

YAML / authored 内容上限 256 KiB，metadata 读取上限 16 KiB；JSON 深度 32、展开节点 65,536；目录扫描最多 10,000 项。HTTP 分页最多 200 条，存储内部最多 500 条，以 UUID 排序，返回 `has_more`。这些是工作负载与协议界限，不是新增训练参数规则。没有引入 Preset 数据库表。

原子发布防止读者看到半份新模板；flush / fsync 不构成断电持久性保证。发布后响应丢失可能导致客户端重试保存另一个完整副本，目前无幂等 key；旧副本仍保持原字节。

## 5. Configuration Diff

当前输入 diff 分别解析 before / after，再比较 canonical authored 或 resolved 值，同时返回双方诊断和上下文。authoring 无效但仍能安全形成 canonical 输入时，可继续显示差异；不能形成时 `diff_available=false`。模型、模式、Schema、源码 revision、设备及输入摘要变化放在 `context_changes`，不混入训练字段。

历史快照入口只比较调用者提供的冻结 JSON、provenance 和 context，不调用 resolver、不读取当前 defaults、不按当前 schema 删除未知字段，也不校验当前源码 revision。历史数据可以包含今日已退出的模型与字段。响应 `source=supplied_snapshots`、`reinterpreted=false`；这是提供数据之间的差异，不是从 Run 仓库自动加载或重新验证历史运行。

`diff_configurations` 区分缺失与 null、false 与 0、int 与 float、正负浮点零；数组和新增/移除的整个对象按原子值比较，已有对象按排序 key 递归。来源变化可以在数值相同时独立显示为 `source_changed`，保留容器来源与子项来源。路径采用 JSON Pointer，动态键没有 dotted-path 歧义。结果是展示记录，不是可执行 JSON Patch。

## 6. HTTP 契约

全部路由使用既有本地 session、Host / Origin、request ID、no-store 和 readiness 门禁。当前实际挂载的 Preset 资源路径为 `/api/v1/configuration-presets`；调用方应按此契约接入，不把架构草案路径当作已实现别名。

| Method / 路径 | 已实现行为 |
| --- | --- |
| `GET /api/v1/configurations/schema` | 必填 model_name，可选 mode，返回完整后端 Schema 与当前 hash |
| `POST /api/v1/configurations/resolve` | 解析一种 authored 输入 + overrides，返回有效性、输入表示、resolved 值与来源 |
| `POST /api/v1/configurations/validate` | 同一权威解析，返回精简验证结果 |
| `POST /api/v1/configurations/export` | template / snapshot YAML 文本与配置对象；无任意路径写文件接口 |
| `POST /api/v1/configurations/diff` | 当前 before / after 输入的 authored / resolved diff |
| `POST /api/v1/configurations/diff/snapshots` | 已冻结、调用者提供的历史数据比较 |
| `POST /api/v1/configuration-presets` | 验证后保存新副本，成功 201 |
| `GET /api/v1/configuration-presets` | 有界分页 metadata |
| `GET /api/v1/configuration-presets/{preset_id}` | 完整性检查后的 metadata、authored 与 YAML 文本 |

请求 DTO 只限制消息结构、字符串/JSON 体积、支持模式和规范 UUID / SHA256，训练参数通过普通 JSON object 传入现有规则。错误边界包括 401/403 本地访问保护、404 Preset 不存在、409 Schema/源码变化或模板损坏/冲突、413 helper 请求/响应超限、422 请求或配置无效、503 未就绪/容量/IO/辅助进程不可用，以及 504 超时。意外异常由既有本地边界生成安全 500 响应。

## 7. 测试与证据

测试使用既有 Windows `cellspace_wsy` 环境、Python `-B`；HTTP 测试运行进程内 ASGI TestClient，不监听端口。大部分解析测试显式指定 CPU，自动设备分支使用受控 torch stub。真实短 helper 用固定命令验证解析结果与原 CLI resolver 一致，不构造模型或启动训练。

| 测试集合 | 已覆盖内容 | 结果 |
| --- | --- | --- |
| `test_configuration_resolution.py` | 双模型五模式等价、digest、alias / override 冲突、变量与科学计数法、字段/表单错误、模型切换不剪字段、来源、真实隐藏 helper、超时/容量/协议、revision 与 watchdog、非零退出超限错误映射 | 21 / 21 PASS，纳入最终全量运行 |
| `test_configuration_presets.py` | YAML 往返、值类型、metadata 分离、副本链、各发布前故障、崩溃 staging、发布后完整副本、UUID 碰撞、损坏/体积/重复键、递归或扩张 alias、路径与真实 Windows junction | 16 / 16 PASS，纳入最终全量运行 |
| `test_configuration_diff.py` | 类型与缺失区别、数组/对象、动态路径、provenance、上下文、历史数据纯比较及限额 | 18 / 18 PASS，纳入最终全量运行 |
| `test_configuration_service.py` | Service / HTTP 往返及显式 null、模板与快照、resume 默认剥离、Schema 冲突、模型切换、historical diff、托管动态键、不触发 Task actor、session/origin/host、错误映射及应用能力 | 20 / 20 PASS，纳入最终全量运行 |
| 完整 Workbench 独立回归 | 既有 329 项契约、SQLite、fake Worker、Task / replay / monitoring、配置兼容及 Schema，加本轮 75 项 | **404 / 404 PASS，80.155 秒；0 failures / errors / skipped** |

最终运行命令：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

`git diff --check` 通过；另对本阶段相关的 20 份 Python / 文档文件检查末尾空白，Python 文件通过 AST 语法解析。`defaults.py` 的 SHA-256 仍为 `42EE49D6F4620263623D7BC46ADE1087B39B054027E364537EC5052EEC428C2B`，架构文档仍为 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`。本轮保留先前阶段的工作区改动，没有回写业务代码、架构文档或历史阶段报告。

完整回归包含既有隐藏 fake Worker 进程测试，没有运行 G0 可见终端矩阵或真实训练测试。收尾时配置 helper / Workbench Worker / 测试 fixture 的遗留 Python 进程计数为 0，报告本地链接检查通过。本报告不把 watchdog spy 当成真实父进程死亡实验，不把 stub 自动设备选择当成 GPU 可用性验证，也不把配置有效当成真实训练验收。

## 8. 剩余范围与技术风险

- P1-08 的基础 Model / Dataset 选择、CSV 输入快照、Static / Resource / Environment Preflight 尚未实现。Task 的既有 `PREFLIGHT_UNAVAILABLE` 默认阻断不变，不能由配置验证绕过。
- 动态前端表单、Preset UI、Diff UI、Run 仓库历史快照加载仍是后续接入；当前能力是后端可调用契约。
- JSON Schema 与 Python 表示/复杂规则仍有差异，表单不能替代服务端显式解析。错误定位保证已能定位的共享字段错误，不承诺所有 Python 语义错误均有精确字段。
- 短 helper 解析会读取继承环境并按现有规则规范化路径；输入摘要与配置源码 hash 不包含外部文件内容、依赖版本或 GPU 状态，不能作为可复现训练的全部证据。
- 固定源码清单需要随配置边界新增文件维护。源码不匹配要求重启，不支持热更新；历史 snapshot diff 刻意不依赖今日源码。
- Preset 为本地不可变副本，仍需后续决定用户可见的重试去重、崩溃 staging 维护与大量模板整理；本轮没有引入自动删除、版本覆盖或复杂模板生命周期。
- 当前模板保存能验证当前环境下的配置语义，保留的 `${...}` 在另一环境展开结果可能不同。显式导入或应用模板时必须重新解析，训练前还需完成后续 Preflight。
