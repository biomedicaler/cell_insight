# P1-06：共享配置字段规格与 Schema

日期：2026-12-11。依据：[架构 P1-06 / §3.2](WORKBENCH_ARCHITECTURE.md)、[P1-05 / G1 验证](WORKBENCH_P1_05_IMPLEMENTATION.md)。

**本轮实现配置字段规则共享、纯 Python Schema 导出和 CLI 兼容性验证。** 没有创建前端、实现配置 HTTP API、安装依赖、启动训练或网络服务；未进入 P1-07。完整 Workbench 回归包含既有有时限的 Windows fake Worker，它们不执行训练 Pipeline。

新增的 Schema 是动态表单所需的后端契约，尚未成为可操作的训练配置页面。应用仍保持 P1-05 stage，`training_configuration` capability 仍为 false；已有 Task 管理和默认 `PREFLIGHT_UNAVAILABLE` 门禁不因本轮改变。

**状态：P1-06 已实现。** 完整 Workbench 回归曾以当时的测试集通过 327 / 327；随后补齐两个 Schema 边界测试和输入阶段描述，最终配置目标回归通过 31 / 31。既有配置安全选择另有 21 / 21 通过。分次结果和未执行的真实训练测试见 §7，不将这些记录表述为一次性 329 项全量运行。

## 1. 实现、文件与依赖方向

| 文件 | 本轮责任 |
| --- | --- |
| [config_spec.py](../src/utils/config_spec.py) | 新增 `FieldSpec` / `ConfigSpecProvider`；共享字段集合、类型、nullable、已有范围/枚举及少量已存在的列表元素规格 |
| [config.py](../src/utils/config.py) | 原有配置入口调用共享规格；保留复杂语义、合并、别名、派生值、路径和恢复逻辑 |
| [defaults.py](../src/utils/defaults.py) | 默认值权威来源，内容保持不变 |
| [schema.py](../workbench/configuration/schema.py) | 机械导出 Draft 2020-12 JSON Schema、默认树、Python 语义说明及内容 hash |
| [ui_metadata.py](../workbench/configuration/ui_metadata.py) | 展示名称、说明、分组、顺序、控件提示、高级参数标记；不持有训练合法性规则 |
| [test_configuration_compat.py](../workbench_tests/test_configuration_compat.py)、[冻结基线](../workbench_tests/fixtures/configuration_p106_baseline.json) | 迁移前后的配置结果、异常、警告、来源与设备选择调用证据比较 |
| [test_schema_contract.py](../workbench_tests/test_schema_contract.py) | Schema 规范、默认树覆盖、边界、UI、hash、复制隔离及纯导出测试 |
| [test_configuration.py](../tests/test_configuration.py) | 既有配置回归补充共享规则与不新增限制的覆盖 |
| [run_workbench_tests.py](../tests/run_workbench_tests.py)、[setup.py](../setup.py) | 独立 Workbench 套件纳入新测试；仅在可选测试依赖声明 `jsonschema==4.26.0` |

依赖方向为 `defaults → config_spec → config.py` 与 `defaults → config_spec → Workbench Schema Exporter`。UI 元数据只在导出端使用。`src.utils.config_spec` 不导入 Workbench、FastAPI、模型或训练模块；原 CLI 不需要 Workbench 依赖即可使用配置规则。

`src/` 中既有业务文件的改动仅限 `config.py` 配置验证层，并新增同层的 `config_spec.py`。模型、Pipeline 算法、训练循环与 `defaults.py` 未改动。默认值文件 SHA-256 保持为：

```text
42EE49D6F4620263623D7BC46ADE1087B39B054027E364537EC5052EEC428C2B
```

## 2. 已迁移的共享规则

`FieldSpec` 描述一个已有字段或容器，包括 Python 类型、nullable、默认值、动态 mapping 标记、范围、枚举、pattern 和已存在的 item_types。默认值采用复制返回，Provider 的字段映射只读；字段来自既有默认树，并补充原配置校验中明确声明的例外，不另建训练参数目录。

本轮移出的规则如下；`config.py` 不再保留它们的第二份执行声明：

| 规则类别 | 迁移内容 |
| --- | --- |
| 字段树 / 类型 | 默认树中的已声明键、未知字段拒绝、Python bool 与数字的区分、有限标量、`target_size` / `rescale` 的特殊类型组合 |
| Nullable | 原 nullable 路径与默认 None 时的类型例外；nullable 不根据默认值是否为 None 自动推断 |
| 范围 | 原 positive / nonnegative 清单、seed 范围、四项 `[0,1]` 字段、Cellpose 主模型 bsize 正值 |
| 枚举 / pattern | 模型与 Pipeline 一致性、CSV 数据类型、已有 optimizer / scheduler / mode 等选项、日志级别、设备字符串格式、辅助模型类型 |
| 列表元素 | 仅原来已要求字符串的 `wandb.tags`、`inference.images`、LoRA target_modules / modules_to_save |
| 开放 mapping | `csv.filter_config`、`evaluation.prediction_dirs`、`inference.ensemble.model1_config` 的既有开放边界 |

校验仍按原阶段执行：完整字段树检查先于模型一致性和范围检查，betas 等复杂规则保留原位置，再执行后续枚举、尺寸和模式语义。迁移没有借机给 dropout、gamma、momentum、未约束列表元素或自由字符串增加限制。

`code_defaults(model_name)` 的实现归入 Provider 所在模块，原 `config.py` 入口继续可用。它仍合成 COMMON_DEFAULTS 与所选 MODEL_DEFAULTS，并保留 Cellpose 的 CSV label / target 默认值和所选 Pipeline 类型；不读取模型 YAML 作为隐藏默认层。

## 3. CLI 与现有配置行为

`resolve_config(model_name, supplied=None, *, config_path=None, overrides=None, mode='api')` 签名保持不变。以下行为仍由原配置路径负责：

- `code defaults < 单份实验 YAML < 显式 overrides` 三层优先级，mapping 合并、父子 override 冲突及重复 YAML key 拒绝。
- 旧别名 canonicalization、FutureWarning、别名冲突；null / false / 0 / 空列表和科学计数法的原有处理。
- `ResolvedConfig` 的 dict 行为、supplied / overrides / source / input_bytes 来源信息，以及已有 ResolvedConfig 的重校验与对象复用。
- 差分学习率冲突、自动 encoder / decoder LR、scheduler 派生值、num_workers=0 时的 loader 规范化。
- 变量展开、项目根路径基准、data_root、命名权重与路径的区别，以及 predict / export / evaluate 模式调整。
- 训练 CSV、target_size、辅助模型输入、Checkpoint 加载及 full resume 的条件和冲突。

错误继续兼容既有 `ValueError`，未改成只能被 Workbench 理解的异常协议。冻结基线同时比较异常类型/消息和警告，检查多错误场景的优先顺序，而不只比较“是否抛错”。原始 resolver 对任意 mode 字符串的行为没有在这次迁移中收紧；Schema Exporter 单独限定五种受支持导出模式。

## 4. Schema 导出契约

已实现的 Python 入口为：

```python
export_schema(model_name, mode="train", *, pipeline_revision)
```

支持内置 `unet` / `cellpose` 和 `api`、`train`、`predict`、`evaluate`、`export` 模式。它不构建模型、不调用 resolver、不检测 CUDA、不读 YAML / 源文件 / Git，也不展开环境变量。`pipeline_revision` 必须由可信调用方显式提供非空标识；当前没有自动计算源码版本的 Configuration Service。

| 返回项 | 含义 |
| --- | --- |
| schema_version | 本轮导出协议版本 1 |
| schema_scope | `canonical_authored`；规范字段下的 authored 配置契约 |
| input_contract | 明确输入阶段在变量展开和别名规范化之后；不接受原始 YAML 模板作为已处理输入，defaults 只是注解 |
| model_name / mode | 本次选择及模式 |
| pipeline_revision | 调用方提供的配置实现修订标识，Exporter 不宣称已核验源码 |
| json_schema | Draft 2020-12；类型、nullable、已有范围/枚举、开放 mapping 和默认值注解 |
| defaults | 所选模型的原始代码默认树，未进行设备、路径或派生值解析 |
| ui_schema | groups 与按字段路径组织的 fields，仅展示信息 |
| server_validation | required=true、权威入口及 Python 规则 ID / 描述 / 关联路径 |
| schema_hash | 除自身以外整份返回契约的确定性 SHA-256 |

每个 Schema 节点包含 `x-field-path` 与 `x-python-types`；根路径为空字符串。当前 unet 有 218 个、cellpose 有 223 个非根字段路径，包含容器节点。规范字段可以部分提供，Schema 不用 `required` 强迫用户填完整默认树。训练模式下 CSV 必填等要求属于 Python 语义检查；`{}` 能通过 authored Schema，并不意味着可开始训练。

这是 **authored 输入的基础契约，不是 frozen resolved Run 的 Schema**。默认值是注解，仍由 resolver 合并；Exporter 不把 device 的 None 改成 CPU，不把相对输出路径改成绝对路径，也不填入自动 tile size、scheduler 或 LR。JSON Schema 的默认值注解本身不负责填充缺失字段。[JSON Schema 注解说明](https://json-schema.org/understanding-json-schema/reference/annotations)

`input_contract.phase` 明确为 `after_variable_expansion_and_alias_canonicalization`，`accepts_raw_yaml_templates=false`、`defaults_are_annotations=true`；Schema 的 `$comment` 也标出该阶段。原始旧别名和 `${...}` 模板不应直接当成已经规范化的 literal 字段值验证。别名转换和变量展开仍属于 Python resolver；例如设备变量模板可能在展开后合法，但不匹配未展开字符串的设备 pattern。P1-07 需要在导入/解析交互中遵守这个阶段，不能在浏览器重写一套变量展开规则或把基础 Schema 拒绝当作原始 YAML 的最终结论。

hash 使用 UTF-8、JSON 键排序、紧凑分隔和有限 JSON 序列化，包含 model、mode、调用方 revision、Schema、原始 defaults、UI 与 server 规则说明。改变这些返回语义会改变 hash；调用方修改某份返回对象不会污染后续导出。**hash 不是源码归档或环境可还原性证明**；Python 复杂规则源码若改变，后续 Service 必须提供相应可信 revision，不能只依赖展示描述恰好变化。

## 5. 明确保留在 Python 的边界

Provider 的 `server_rules()` 描述复杂规则而不再次执行一套逻辑。以下仍交给 `config.py`：betas 的二元素形状与分量、target_size 形状及 Cellpose 模型匹配、quantile 顺序、精度模式冲突、辅助模型配置、训练输入条件、Checkpoint / resume 冲突、变量/路径和派生值。

需要保留的表示差异包括：

- JSON Schema 的 integer 可以接受数值 `1.0`，原 Python int 字段拒绝 float。导出的 `x-python-types` 和 `python-representation` 规则说明该差异；服务器最终检查不能省略。[JSON Schema 数值类型说明](https://json-schema.org/understanding-json-schema/reference/numeric)
- Python 的 target_size 可以接受 tuple；JSON 使用数组表达。普通数组未指定 item_types 时保持自由元素，不根据默认数组的样例猜规则。
- 三个开放 mapping 允许动态键。辅助 `model1_config` 的后续校验使用辅助模型类型树，不套用主模型的全部范围条件；这次没有悄悄改变既有接受集合。
- `logging.level`、设备格式等字段使用共享 literal 约束；原始模板字符串需要先由 resolver 处理。JSON 没有非字符串对象键或非有限数；不能把 Python 的所有可表达值都宣称为 JSON 表单等价物。
- 基础 Schema 允许某个值，仅表示机械字段约束未拒绝它。复杂形状、交叉条件、环境和输入文件仍可能在权威解析或后续 Preflight 中失败。

本轮以 Draft 2020-12 validation vocabulary 为机械导出依据，未建立另一套 JavaScript 业务验证规则。[JSON Schema Validation 规范](https://json-schema.org/draft/2020-12/json-schema-validation)

## 6. UI Metadata 的约束

`build_ui_schema(provider)` 为每个非根字段生成默认展示信息，再应用少量静态展示覆盖。输出为 `groups: [{id,label,order}]` 和 `fields: {path: metadata}`。

允许的字段键仅为 label、description、group、order、widget、advanced；min/max、enum、default、validation 等业务规则不能进入元数据。控件建议从共享字段类型和 choices 机械选择，复杂 union / 开放 mapping 使用通用 JSON 控件提示，不删掉无法提供专用控件的字段。

这些信息只是未来动态表单的输入。尚未实现 React 页面、表单状态、客户端提交、Schema 过期冲突处理或配置 API；元数据中存在一个字段不等于 UI 已可操作该字段。

## 7. 测试与证据

冻结基线文件记录迁移前 resolver 的归一化结果 hash、异常、警告、来源和设备选择调用证据，覆盖 **287 个场景**。它是测试数据，不包含第二份可执行的旧配置验证器。路径仅为测试证据作可移植归一化；自动设备选择使用受控 stub，不触发训练或 GPU 执行。

捕获时原始 `config.py` 的 SHA-256：

```text
F039CEDE94DC3D853584D1692999552341774E97F80EF073463D678397AA0207
```

| 验证集合 | 范围 | 结果 |
| --- | --- | --- |
| test_configuration_compat.py | 11 个测试，分组核对 287 个冻结场景：模型/模式、null/type/range、别名、YAML、override、派生值、路径、恢复及错误顺序 | 已通过 |
| test_schema_contract.py | 最终 20 个测试：双模型五模式、规范与默认覆盖、基础类型范围、自由 mapping/list、Python 差异、UI、hash、纯导出及原始变量输入阶段 | 与 compat 组合的最终目标回归 31 / 31 PASS，1.779 秒 |
| 既有 test_configuration.py 的安全选择 | 21 个非真实训练测试，包括配置来源与 mock 下的入口传参 | 21 / 21 PASS，1.565 秒 |
| 完整 Workbench 独立套件 | 当时的 298 项既有回归 + compat 11 项 + Schema 18 项 | 327 / 327 PASS，83.582 秒，0 failures / errors / skipped |

完整回归之后增加了两个 Schema 边界测试，并补充输入阶段描述；最终重新运行配置目标集合，覆盖最新的 Schema 20 项与 compat 11 项，全部通过。当前 runner 可发现 329 项测试，本轮没有再次重复整套 fake Worker 回归，因此没有记录“一次 329 / 329”的结果。

**唯一真实 CPU 训练方法 `test_real_cpu_train_checkpoint_and_resume_use_final_configuration` 没有加入本轮选择集合。** 这是明确未执行的训练验收，不是通过 skip 让整份训练测试显示为通过，也没有声称本轮运行了训练/恢复。

新 Schema 测试在独立进程中禁止导入 torch / wandb / src.models / src.pipeline，并禁止源文件读取、socket 创建与 Popen，确认仅导入/导出不触碰运行时设施。双模型默认树中所有非根路径都能在 Schema 和 UI 元数据中找到。`jsonschema` 4.26.0 已存在于本机，仅增加可选测试依赖声明，没有执行安装。

`git diff --check` 通过；提示中的 LF / CRLF 信息不是检查失败。默认值 hash 与 §1 一致，架构文档 SHA-256 仍为 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`，本轮未回写架构或历史阶段报告。Pipeline、training、models 和四个既有 CLI 入口差异检查均无改动；收尾时本仓库 fixture 遗留进程计数为 0。

独立 Workbench 回归入口为：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

该入口选择明确的 Workbench 模块，不自动收集包含真实训练的旧配置测试方法。运行环境为现有 Windows、Python 3.13.5、`cellspace_wsy`。

## 8. 尚未实现与后续验收

本轮完成共享规格和 Schema 基础；下一项仍按架构为 **P1-07 Configuration Service、Presets 与 Diff**。尚未提供 resolve / validate / export / schema HTTP API、字段错误响应、模板保存、authored / resolved Diff 或服务端自动源码 revision。没有因此宣称 G2 输入与 Preflight 闭环完成。

配置规则仍存在明确的 Python-only 语义和表示差异。未来前端应基于后端规格提供输入提示，并保留显式解析动作；实际创建/启动任务前必须执行权威 Python 校验及后续 Preflight。新的参数规则或原先自由字段的收紧应单独变更与验收，不混入这次兼容迁移。

第三方模型插件的通用 Schema、环境/文件可用性检查、实际资源探测和真实训练 hooks 属于后续任务。当前导出只覆盖代码默认值支持的两个内置模型，不扫描模型目录或构造模型来推测能力。
