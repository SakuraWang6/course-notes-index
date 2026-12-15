# Course Notes Index · 课件浏览与检索

把自己的 PowerPoint 讲义做成可翻页、可搜索的本地资料库。输入问题后，侧栏先显示命中的幻灯片，模型随后在备注栏生成回答。点击回答中的页码可以回到原文核对。没有可用模型时，仍可检索课件。

仓库只提供程序、空数据目录、配置示例和合成测试。课件、题库和凭据需要在本机准备。

## 本机运行

需要 Python 3.11 或更新版本、uv 和 LibreOffice。macOS 可将 LibreOffice 安装到「应用程序」，其他环境需能找到 `soffice`。仅在需要本机生成答案时安装并启动 Ollama。

在仓库根目录执行以下命令。

```bash
uv sync --frozen
mkdir -p courseware
```

将自己的 `.pptx` 文件放在 `courseware/`。每章放一份，文件名包含「第0章」至「第8章」之一，可另放一份文件名中含「复习」的讲义。章号用于关联索引和图片，重复的章号会覆盖对应图片。当前版本只支持这一组章号。

```bash
# 可选，首次下载模型需要联网
ollama pull qwen3.5:4b

# 构建文字索引并生成原图与缩略图
uv run --frozen python scripts/build_index.py --offline
uv run --frozen python scripts/render_slides.py

# 启动仅监听回环地址的服务
./run.sh
```

打开 [本机课件浏览器](http://127.0.0.1:8090/)。首次建索引会从标题、正文、表格、备注和图表中提取文字。原图生成依赖系统字体。课件替换后，停止服务并重新执行两个构建命令，若同名课件的图表有变化，先移走旧的 `data/ocr_cache.json`、`data/raster_converted/` 等缓存。

LibreOffice 只在预处理阶段转换文档和矢量图。每次使用独立临时配置，转换串行执行。macOS 环境无法确认可安全启动时，脚本会给出错误并停止。日常翻页和答题无需常驻办公软件。

## 模型与隐私

默认配置只启用回环地址的 Ollama。点右上角可以切换模型，同一标签页刷新后保留选择。备注栏显示当前答案实际使用的模型。

| 选择 | 问题和课件片段去向 |
| --- | --- |
| 本机离线 | 本机检索和本机 Ollama，禁用联网测速 |
| 公司内网 | 本机检索，向选中的内网模型发送相关片段。副本均不可用时尝试本机，不调用付费接口 |
| 付费模型 | 同一模型的渠道自动切换，均不可用时尝试本机 |
| 自动选择 | 按配置顺序尝试可用服务，最后尝试本机。配置了远程向量服务时会向它发送查询 |

点「测速」只发送固定短句。面板记录首字时间、总用时和每秒非空白字符数，包含同模型切换时的等待时间。Ollama 有生成统计时另列 token/s。测速和实际答题分别标注来源，记录随服务重启清空。付费模型的测速也可能产生费用。

线上 Qwen4-Max 处理论述题时，输出上限为 4,096 token，单次请求总时限至少为 50 秒。两个限制跟随实际答题模型，首字超时仍按各渠道配置执行。其他模型的论述题上限为 2,200 token，其他题型为 1,400 token。

### 可选的联网配置

将 `config.example.json` 复制为 `config.local.json`，仅修改本机副本。把所需组的 `base_url` 和 `models` 换成自己的 OpenAI 兼容接口地址和模型名。示例中的 `.invalid` 地址无法用于请求。通过操作系统或密钥管理器设置 `api_key_env` 所指的环境变量，再重启服务。无需把密钥写入文件。

- 付费模型按名称聚合，忽略大小写。不同版本分别显示。
- 内网组指定 `"scope": "company"`。使用 `latency_round_robin` 时，末尾为 `-Local-01`、`-Local-02` 等的副本合并为一项，与同名付费模型独立。
- 如果确实需要远程索引，可给已配置的服务组加上 `embedding_model`，并在构建时去掉 `--offline`。此时可能会发送课件正文、备注和图片。单独使用 `--no-vlm` 仅关闭远程图像解析。处理私密资料时使用离线构建和「本机离线」。

## 操作

| 快捷键 | 功能 |
| --- | --- |
| `/` | 聚焦查找框，支持粘贴多行选择题 |
| `←`、`→` | 上一页、下一页 |
| `↑`、`↓` 或 `1` 至 `9` | 切换命中页 |
| `Tab` | 隐藏问答，临时浏览课件。再按一次恢复问题、答案、页码和原先的展开状态 |
| `N` | 收放备注栏。收起时提问仍会跳到命中页，答完也不会自动展开 |
| `Z` | 切换缩放 |
| `Esc` | 优先关闭模型面板，再清空查找 |

提交问题后可直接按 `Tab`。在输入框、模型面板中或用键盘浏览控件时，`Tab` 仍会移到下一个控件，`Shift+Tab` 回到上一个控件。

隐藏期间仍会继续生成答案。问答仅保留在当前页面，清空查找、提交新问题或刷新都会丢弃上次回答。讲者备注与答题结果分开显示，不会写回课件。

上下拖动备注栏顶部的横条可调节高度，双击恢复默认值。横条获得焦点时可用 `↑` 和 `↓` 微调，按住 `Shift` 加大步幅。浏览器记住高度和手动收放状态。

## 测试与自备题库

```bash
uv run --frozen python -m pytest -q
```

单元测试使用临时数据与模拟接口，不需要真实课件、凭据或运行中的模型。可选评测读取本机的 `tests/exam_benchmark.json`。文件为 JSON 数组，下面是一个自定义格式示例，需按自己的资料填写答案和页码。

```json
[
  {
    "id": "demo-1",
    "type": "tf",
    "query": "判断：示例图书馆在星期一开放。",
    "expected_tf": "正确",
    "expected_slides": [{"chapter_order": 1, "slide_no": 2}]
  }
]
```

选择题使用 `mcq` 和 `expected_option`，简答、论述使用 `short`、`essay` 和非空的 `required_keywords` 数组。评测会记录原题、回答、页码和用时。关键词覆盖率仅供参考，重要结论需回到原文核验。

```bash
uv run --frozen python scripts/eval_accuracy.py --offline --expect-model qwen3.5:4b --output data/eval_report.json
```

### 比较不同渠道

用 `--bank` 指定自己的题库，可重复传入多份文件，各题库之间的题号须唯一。默认使用 `tests/exam_benchmark.json`。`--per-type N` 按合并顺序取每种题型的前 N 题。

```bash
# 仅检测本机检索结果，不请求模型
uv run --frozen python scripts/eval_accuracy.py --retrieval-only --output data/retrieval.json

# 列出所有渠道，不发起推理
uv run --frozen python scripts/compare_models.py --all --per-channel --list

# 每种题型最多取两题，仅使用本机模型
uv run --frozen python scripts/compare_models.py --scope local --per-channel --per-type 2 --output data/compare_local.json
uv run --frozen python scripts/channel_report.py data/compare_local.json --output data/comparison.html
```

对照脚本默认只测本机，关闭远程向量检索。`--per-channel` 固定每个渠道独立作答，省略时同一模型的不同渠道可相互接替。若使用 `--scope company`、`--scope online` 或 `--all` 进行推理，问题和检索到的课件片段会发给所选服务，可能包含讲者备注，也可能产生费用。

`channel_report.py` 可同时读取多份同题、同顺序的独立渠道记录。超时和截断计入失败率，HTML 报告的成绩和平均用时只统计完整回答。原始 JSON 汇总将未完成的题计零分。两种文件都含私有资料，请保存在本机。

## 提交代码前

`courseware/`、`data/` 下生成的文件、私有配置、环境文件和自备题库已列入 `.gitignore`。不要把它们复制进源码、示例配置或文档。提交前可用 `git diff --cached` 核对内容。
