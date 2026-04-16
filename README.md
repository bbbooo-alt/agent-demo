# ReAct Agent MVP

这是一个支持**多轮 ReAct** 的最小可运行 Agent 示例，并且已经接入美团 LongCat（OpenAI 兼容格式）作为真实 LLM 后端。

## 核心目标

ReAct 的核心不是“一次计划、一次执行、一次总结”，而是：

- 先思考当前该做什么（Thought）
- 再执行一个工具动作（Action）
- 读取工具返回结果（Observation）
- 根据 Observation 再进入下一轮思考
- 直到模型输出 Final 结束循环

## 接入的模型

本项目使用美团 LongCat 的 OpenAI 兼容接口：

- API 地址：`https://api.longcat.chat/openai/v1/chat/completions`
- 模型名：`LongCat-Flash-Chat`

## 环境变量配置

请在本地设置以下环境变量：

- `LONGCAT_API_KEY`：你的 LongCat App Key
- `LONGCAT_MODEL`：可选，默认 `LongCat-Flash-Chat`
- `LONGCAT_MAX_TOKENS`：可选，默认 `1000`
- `LONGCAT_TEMPERATURE`：可选，默认 `0.7`
- `AGENT_QUESTION`：可选，默认 `2 + 3 * 4`
- `AGENT_MAX_STEPS`：可选，默认 `5`

注意：

- 不建议把 API Key 直接写死到代码里
- 可以放在 `.env` 文件中，由 `python-dotenv` 自动读取

## 多轮 ReAct 的数据流

### 1. 用户输入

用户通过环境变量 `AGENT_QUESTION` 或默认问题输入一个问题。

### 2. 构造上下文 `build_prompt(question)`

每一轮都会把下面信息拼进 prompt：

- 当前问题
- 已有历史轨迹 `history`
- 可用工具列表
- 输出格式要求

这样模型每一轮都能看到“当前处于哪一步”，从而继续推理。

### 3. 调用 LongCat `ask_llm(prompt)`

Agent 使用 OpenAI SDK 调用 LongCat：

- `base_url = https://api.longcat.chat/openai`
- `model = LongCat-Flash-Chat`
- `messages = [{role: user, content: prompt}]`

模型需要输出以下两种格式之一：

- `Thought: ...\nAction: 工具名\nAction Input: ...`
- `Thought: ...\nFinal: ...`

### 4. 执行动作 `execute_action(action, action_input)`

Agent 根据模型返回的 `Action` 找到对应工具并执行。

例如：

- `Action: calculator`
- `Action Input: 2 + 3 * 4`

工具输出后，Agent 会把结果包装成：

- `Observation: 14`

### 5. 写入历史轨迹 `history`

每轮都会记录：

- thought
- action
- action_input
- observation

这样下一轮 prompt 能看到前面发生了什么。

### 6. 停止条件

多轮循环会在以下情况结束：

- 模型输出 `Final: ...`
- 达到最大步数 `AGENT_MAX_STEPS`
- 模型输出无效结果

## 代码结构

- `src/main.py`：多轮 ReAct Agent 实现 + LongCat 接入
- `requirements.txt`：依赖

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行方式

Windows PowerShell 示例：

```powershell
$env:LONGCAT_API_KEY="你的AppKey"
$env:AGENT_QUESTION="10 / 2 + 3"
python src/main.py
```

如果你已经在 `.env` 文件中配置了 `LONGCAT_API_KEY`，则可以直接运行：

```bash
python src/main.py
```

## 重要说明

你提供的 API Key 已经被我识别出来，但我**没有把它写进代码或文档**，避免明文泄露。请你使用环境变量或 `.env` 文件保存密钥。

## 下一步建议

- 给模型输出增加更严格的格式校验
- 增加搜索、文件读取、RAG 检索等工具
- 把 history 持久化成可观测日志
- 将 prompt 拆分到独立模块，便于维护
