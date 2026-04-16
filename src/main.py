from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable

from dotenv import load_dotenv
from openai import OpenAI


@dataclass
class ToolResult:
    """记录一次工具调用的完整结果。"""

    name: str
    input: str
    output: str


class CalculatorTool:
    """只负责计算简单算术表达式的工具。"""

    name = "calculator"
    description = "计算简单数学表达式"

    def run(self, expression: str) -> str:
        """执行算术表达式计算。"""

        allowed = re.fullmatch(r"[0-9\s\+\-\*\/\(\)\.]+", expression)
        if not allowed:
            return "表达式包含非法字符"
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except Exception as exc:
            return f"计算失败: {exc}"


@dataclass
class ReActStep:
    """表示一轮 ReAct 中的单个步骤。"""

    thought: str
    action: str | None = None
    action_input: str | None = None
    observation: str | None = None


class LongCatLLMClient:
    """LongCat OpenAI 兼容接口封装。

    这个类把美团 LongCat 的 OpenAI 格式接口封装成一个可调用对象，
    这样 ReActAgent 只需要关心“输入 prompt -> 输出文本”，无需关心底层 SDK 细节。
    """

    def __init__(self, api_key: str, model: str = "LongCat-Flash-Chat") -> None:
        self.client = OpenAI(api_key=api_key, base_url="https://api.longcat.chat/openai")
        self.model = model

    def __call__(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=int(os.getenv("LONGCAT_MAX_TOKENS", "1000")),
            temperature=float(os.getenv("LONGCAT_TEMPERATURE", "0.7")),
        )
        return response.choices[0].message.content or ""


class ReActAgent:
    """一个真正支持多轮循环的 ReAct 风格 Agent。"""

    def __init__(self, tools: dict[str, object], llm_client: Callable[[str], str] | None = None, max_steps: int = 5) -> None:
        self.tools = tools
        self.llm_client = llm_client
        self.max_steps = max_steps
        self.history: list[dict[str, str]] = []

    def build_prompt(self, question: str) -> str:
        """把当前问题、历史轨迹、工具列表拼成下一轮模型输入。"""

        tool_desc = "\n".join(f"- {name}: {tool.description}" for name, tool in self.tools.items())
        trajectory = "\n".join(
            f"Step {idx + 1}: Thought={item.get('thought', '')}; Action={item.get('action', '')}; "
            f"Action Input={item.get('action_input', '')}; Observation={item.get('observation', '')}"
            for idx, item in enumerate(self.history)
        )
        return (
            "你是一个遵循 ReAct 的 agent。\n"
            "你必须在每一轮输出以下格式之一：\n"
            "1. Thought: ...\nAction: 工具名\nAction Input: ...\n"
            "2. Thought: ...\nFinal: ...\n\n"
            f"可用工具:\n{tool_desc or '- 无'}\n\n"
            f"历史轨迹:\n{trajectory or '- 无'}\n\n"
            f"当前问题:\n{question}\n"
        )

    def ask_llm(self, prompt: str) -> str:
        """调用模型生成下一步决策。"""

        if self.llm_client:
            return self.llm_client(prompt)
        return self.rule_based_reasoning(prompt)

    def rule_based_reasoning(self, prompt: str) -> str:
        """没有接入模型时，用规则模拟多轮 ReAct。"""

        if not self.history:
            question_match = re.search(r"当前问题:\n(.+)$", prompt, re.S)
            question = question_match.group(1).strip() if question_match else prompt
            if any(op in question for op in ["+", "-", "*", "/"]):
                return f"Thought: 这个问题可以直接交给计算器。\nAction: calculator\nAction Input: {question}"
            return "Thought: 当前没有合适工具。\nFinal: 我暂时只能处理简单数学问题。"

        last_obs = self.history[-1].get("observation", "")
        return f"Thought: 我已经拿到工具结果，可以直接回答。\nFinal: 计算结果是 {last_obs.replace('Observation: ', '')}"

    def parse_model_output(self, text: str) -> ReActStep:
        """解析模型输出，提取 Thought / Action / Observation / Final 信息。"""

        thought_match = re.search(r"Thought:\s*(.+)", text)
        action_match = re.search(r"Action:\s*(\w+)", text)
        action_input_match = re.search(r"Action Input:\s*(.+)", text, re.S)
        final_match = re.search(r"Final:\s*(.+)", text, re.S)

        thought = thought_match.group(1).strip() if thought_match else ""
        if final_match:
            return ReActStep(thought=thought, observation=f"Final: {final_match.group(1).strip()}")
        return ReActStep(
            thought=thought,
            action=action_match.group(1).strip() if action_match else None,
            action_input=action_input_match.group(1).strip() if action_input_match else None,
        )

    def execute_action(self, action: str, action_input: str) -> str:
        """执行某个工具动作，并返回 observation。"""

        tool = self.tools.get(action)
        if tool is None:
            return f"Observation: 未找到工具: {action}"

        output = tool.run(action_input)
        self.history.append(ToolResult(action, action_input, output).__dict__)
        return f"Observation: {output}"

    def run(self, question: str) -> str:
        """多轮 ReAct 主循环。"""

        self.history.clear()
        final_answer = ""

        for _ in range(self.max_steps):
            prompt = self.build_prompt(question)
            model_output = self.ask_llm(prompt)
            step = self.parse_model_output(model_output)

            current_record = {
                "thought": step.thought,
                "action": step.action or "",
                "action_input": step.action_input or "",
                "observation": step.observation or "",
            }

            if step.observation and step.observation.startswith("Final:"):
                final_answer = step.observation.replace("Final:", "", 1).strip()
                self.history.append(current_record)
                break

            if step.action:
                observation = self.execute_action(step.action, step.action_input or "")
                current_record["observation"] = observation
                self.history.append(current_record)
                continue

            final_answer = "模型未返回有效动作或最终答案"
            self.history.append(current_record)
            break

        if not final_answer and self.history:
            last_observation = self.history[-1].get("observation", "")
            if last_observation.startswith("Observation:"):
                final_answer = last_observation.replace("Observation:", "", 1).strip()

        return final_answer or "未能生成答案"


def build_llm_client() -> Callable[[str], str] | None:
    """根据环境变量构造 LongCat 客户端。

    需要设置：
    - LONGCAT_API_KEY: LongCat 的 App Key

    可选设置：
    - LONGCAT_MODEL: 默认 LongCat-Flash-Chat
    - LONGCAT_MAX_TOKENS: 默认 1000
    - LONGCAT_TEMPERATURE: 默认 0.7
    """

    api_key = os.getenv("LONGCAT_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("LONGCAT_MODEL", "LongCat-Flash-Chat")
    return LongCatLLMClient(api_key=api_key, model=model)


def main() -> None:
    """程序入口。"""

    load_dotenv()
    tool = CalculatorTool()
    agent = ReActAgent({tool.name: tool}, llm_client=build_llm_client(), max_steps=int(os.getenv("AGENT_MAX_STEPS", "5")))
    question = os.getenv("AGENT_QUESTION", "2 + 3 * 4")
    print(agent.run(question))


if __name__ == "__main__":
    main()
