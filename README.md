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
| `N`、`Z` | 折叠备注、切换缩放 |
| `Esc` | 优先关闭模型面板，再清空查找 |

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

## 提交代码前

`courseware/`、`data/` 下生成的文件、私有配置、环境文件和自备题库已列入 `.gitignore`。不要把它们复制进源码、示例配置或文档。提交前可用 `git diff --cached` 核对内容。
