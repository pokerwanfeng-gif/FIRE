#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API 推理模块（并行 & 工具调用）
- 仅两种工具：code（Python执行）、terminal（Shell执行），由本地 sandbox 执行
- 每题/每任务“独立沙盒会话”：Create → 使用 → Destroy（线程本地记录 session_id）
- 标准 function calling 流程：assistant -> tool_calls -> tool(messages) -> assistant ...
- 可选 --avg_of_n：同一题重复跑 n 次，每次传入不同 API seed；n>1 时按轮次写入多个 jsonl（*_run0 / _run1 / …），便于分别评测
- 结果增强：
  * conversation_history（含 assistant / tool_call）
  * final_model_output：按你要求“单 assistant 累积 + 每轮紧接真实 <tool_returns>”的**离线重建串**
  * last_iteration_output：最后一轮 assistant 的原始文本（未拼 returns）
  * reasoning_content / reasoning_turns：最后一轮推理文本 & 每轮 assistant 的推理片段（如 deepseek-reasoner）
"""

import json
import os
import random
import secrets
import time
import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import AzureOpenAI, OpenAI, DefaultHttpxClient
import yaml
import base64
from local_sandbox import create_sandbox, destroy_sandbox, sandbox_write_file


# 工具分发 & 线程本地 session_id
from tool_utils import tool_dispatcher, set_session_id, clear_session_id


SANDBOX_MODE_PERSISTENT_TASK = "persistent_task"
SANDBOX_MODE_FRESH_PER_ROUND = "fresh_per_round"
VALID_SANDBOX_MODES = {
    SANDBOX_MODE_PERSISTENT_TASK,
    SANDBOX_MODE_FRESH_PER_ROUND,
}


# ---------------- 配置 & 客户端 ----------------
def build_api_client(base_url: str, api_version: str, api_key: str, model_config: Optional[Dict[str, Any]] = None) -> AzureOpenAI | OpenAI:
    """
    根据模型配置创建客户端：
    - ark / vllm / 纯 OpenAI 兼容服务使用 OpenAI 客户端
    - 其他走 AzureOpenAI（默认逻辑保持不变）
    """
    model_config = model_config or {}

    # vllm 场景禁用代理，避免走环境代理导致连接失败
    disable_proxy = model_config.get("disable_proxy", False)
    if disable_proxy:
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ.pop(k, None)

    client_timeout = model_config.get("client_timeout", 60)
    http_client = DefaultHttpxClient(trust_env=not disable_proxy, timeout=client_timeout)

    use_openai_client = (
        model_config.get("client_type") == "openai"
        or model_config.get("is_vllm", False)
        or model_config.get("use_openai_client", False)
        or "ark" in base_url  # 保持原有 ark 判断
        or base_url.rstrip("/").endswith("/v1")  # 常见 vllm OpenAI 兼容路径
        or "deepseek.com" in (base_url or "").lower()  # DeepSeek 官方 OpenAI 兼容
    )

    if use_openai_client:
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
        )

    return AzureOpenAI(
        azure_endpoint=base_url,
        api_version=api_version,
        api_key=api_key,
    )


def load_api_config(model_name: str) -> Dict[str, Any]:
    """加载 api_config.yaml 中指定模型的配置。

    查找顺序：$FIRE_API_CONFIG → 当前工作目录 → 本文件所在目录。
    支持 `api_key_env` 字段：若该环境变量存在，则用它覆盖 yaml 里的 api_key。
    """
    candidates = []
    env_path = os.environ.get("FIRE_API_CONFIG")
    if env_path:
        candidates.append(env_path)
    candidates.append("api_config.yaml")
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_config.yaml"))

    config_path = None
    for p in candidates:
        if p and os.path.isfile(p):
            config_path = p
            break
    if config_path is None:
        print("加载模型配置失败: 找不到 api_config.yaml")
        return {}

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        defaults = config.get('defaults', {}) or {}
        models = config.get('models', {}) or {}
        if model_name not in models:
            print(f"警告: 模型 '{model_name}' 在配置文件中未找到，使用默认配置")
            return defaults
        model_config = defaults.copy()
        model_config.update(models[model_name])
        env_name = model_config.get("api_key_env")
        if env_name:
            v = os.environ.get(env_name)
            if v:
                model_config["api_key"] = v
        return model_config
    except Exception as e:
        print(f"加载模型配置失败: {e}")
        return {}


def load_tool_config() -> List[Dict[str, Any]]:
    """只需要两种工具（code / terminal）"""
    try:
        with open("tool_config.yaml", 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            print(config)
        return config.get('tools', [])
    except Exception as e:
        print(f"加载工具配置失败: {e}")
        return []


# ---------------- 重试 & thinking ----------------
def is_rate_limit_error(error_message: str) -> bool:
    em = error_message.lower()
    if re.search(r"(^|\\D)429(\\D|$)", em):
        return True

    rate_limit_indicators = [
        "rate limit", "rate_limit", "ratelimit",
        "too many requests", "quota exceeded",
        "throttled", "throttling", "限流", "频率限制",
        "请求过于频繁", "concurrent requests",
        "reach token limit",
    ]
    return any(ind in em for ind in rate_limit_indicators)


def is_context_length_error(error_message: str) -> bool:
    """检测是否为上下文长度超限类错误。先排除限流，避免 'reach token limit'(429) 被误判。"""
    if is_rate_limit_error(error_message):
        return False
    em = re.sub(r"\s+", " ", error_message.lower()).strip()
    indicators = [
        "context_length_exceeded",
        "context length", "maximum context", "too many tokens",
        "input is too long", "prompt is too long",
        "input tokens exceed", "input tokens exceeded",
        "configured limit", "messages resulted in",
        "reduce the length of the messages",
        "message is too long", "length limit", "exceeds the context",
        "context window", "max_tokens",
        "模型回复超长", "上下文长度",
    ]
    if any(i in em for i in indicators):
        return True

    # vLLM / OpenAI 兼容接口常见 400 文案：
    # "This model's maximum context length is 32768 tokens. However, you requested
    # 34299 tokens (30203 in the messages, 4096 in the completion)."
    token_budget_patterns = [
        "maximum context length is",
        "requested ",
        " in the messages",
        " in the completion",
    ]
    if all(p in em for p in token_budget_patterns):
        return True

    openai_limit_patterns = [
        "input tokens",
        "configured limit",
        "your messages resulted in",
    ]
    return all(p in em for p in openai_limit_patterns)


def exponential_backoff(attempt: int, base_delay: float = 1.0, max_delay: float = 60.0) -> float:
    delay = min(base_delay * (2 ** attempt), max_delay)
    jitter = delay * 0.1 * (time.time() % 1)
    return delay + jitter


def build_thinking_config(model_name: str, model_config: Dict[str, Any], thinking_mode: bool) -> Dict[str, Any]:
    if not thinking_mode or not model_config.get("thinking_enabled", True):
        return {}
    # DeepSeek 官方：reasoner 在服务端完成推理，勿传 OpenAI/GPT 的 reasoning 扩展字段
    if "deepseek" in model_name.lower():
        return {}
    thinking_budget_tokens = model_config.get("thinking_budget_tokens", 4096)
    if "gemini" in model_name.lower():
        return {"extra_body": {"thinking": {"include_thoughts": True, "budget_tokens": thinking_budget_tokens}}}
    elif "gpt" in model_name.lower():
        return {
            "reasoning_effort": "medium",
            "extra_body": {"reasoning": {"effort": "medium"}}
        }
    return {}


def extract_thinking_info(completion: Any, model_name: str) -> str:
    """提取本轮思考或推理文本。"""
    if not hasattr(completion, 'choices') or not completion.choices:
        return ""
    msg = completion.choices[0].message
    # 1) 直接属性（OpenAI SDK / DeepSeek 官方兼容）
    for attr in ("reasoning_content", "thinking", "reasoning"):
        v = getattr(msg, attr, None)
        if v is not None and str(v).strip():
            return str(v).strip()
    # 2) Pydantic v2 model_dump（部分网关把 reasoning 只放在 dump 里）
    dump_fn = getattr(msg, "model_dump", None)
    if callable(dump_fn):
        try:
            d = dump_fn(exclude_none=True)
            for key in ("reasoning_content", "thinking", "reasoning"):
                if d.get(key):
                    return str(d[key]).strip()
        except Exception:
            pass
    # 3) dict 形态
    if isinstance(msg, dict):
        for key in ("reasoning_content", "thinking", "reasoning"):
            if msg.get(key):
                return str(msg[key]).strip()
    return ""


def _reasoning_turns_from_history(conversation_history: List[Dict]) -> List[str]:
    """从 conversation_history 里收集每轮 assistant 的 thinking/reasoning（多轮工具时有多段）。"""
    out: List[str] = []
    for m in conversation_history:
        if m.get("role") != "assistant":
            continue
        t = m.get("reasoning_content") or m.get("thinking")
        if t is not None and str(t).strip():
            out.append(str(t).strip())
    return out


# ---------------- 消息构造/工具回填 ----------------
def _validate_sandbox_mode(sandbox_mode: str) -> str:
    if sandbox_mode not in VALID_SANDBOX_MODES:
        raise ValueError(
            f"不支持的 sandbox_mode: {sandbox_mode}，可选: {sorted(VALID_SANDBOX_MODES)}"
        )
    return sandbox_mode


def _extract_session_id(sess_obj: Any) -> str:
    try:
        sess_payload = sess_obj.as_dict().get("return")
        if isinstance(sess_payload, str):
            return json.loads(sess_payload)["session_id"]
        if isinstance(sess_payload, dict):
            return sess_payload["session_id"]
        return json.loads(sess_payload)["session_id"]
    except Exception as e:
        raise RuntimeError(f"CreateSandbox 解析失败: {e}") from e


def _create_sandbox_session() -> str:
    return _extract_session_id(create_sandbox())


def _destroy_sandbox_session(session_id: Optional[str]) -> None:
    if not session_id:
        return
    try:
        destroy_sandbox(session_id=session_id)
    except Exception:
        pass


def _dispatch_tool_calls(
    tool_payloads: List[Dict[str, Any]],
    sandbox_mode: str,
    prewrites: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    sandbox_mode = _validate_sandbox_mode(sandbox_mode)
    round_meta: Dict[str, Any] = {
        "sandbox_mode": sandbox_mode,
        "tool_call_count": len(tool_payloads),
        "sandbox_created": False,
    }
    created_round_sandbox = False
    session_id: Optional[str] = None

    if sandbox_mode == SANDBOX_MODE_FRESH_PER_ROUND and tool_payloads:
        session_id = _create_sandbox_session()
        set_session_id(session_id)
        created_round_sandbox = True
        round_meta["sandbox_created"] = True
        round_meta["session_id"] = session_id
        if prewrites:
            round_meta["prewrite_status"] = _write_prewrites_to_sandbox(session_id, prewrites)

    try:
        tool_results: List[str] = []
        for payload in tool_payloads:
            tool_results.append(
                tool_dispatcher(
                    {
                        "name": payload.get("name"),
                        "arguments": payload.get("arguments", {}),
                    }
                )
            )
        return tool_results, round_meta
    finally:
        if created_round_sandbox:
            clear_session_id()
            _destroy_sandbox_session(session_id)


def process_tool_calls(
    tool_calls: List[Any],
    model_name: str,
    sandbox_mode: str = SANDBOX_MODE_PERSISTENT_TASK,
    prewrites: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict], List[Dict], Dict[str, Any]]:
    """
    执行工具调用，返回：
    - tool_messages: 供 API 消息的 {"role":"tool","tool_call_id":..., "content": "..."}
    - conversation_updates: 供 history 记录的 {"role":"tool_call","name":..,"args":..,"content": "..."}
    """
    tool_payloads = [
        {
            "id": tool_call.id,
            "name": tool_call.function.name,
            "arguments": tool_call.function.arguments,
        }
        for tool_call in tool_calls
    ]
    tool_results, round_meta = _dispatch_tool_calls(tool_payloads, sandbox_mode, prewrites)
    tool_messages = []
    conversation_updates = []
    for tool_call, tool_result in zip(tool_calls, tool_results):
        tool_messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": tool_result
        })
        conversation_updates.append({
            "role": "tool_call",
            "name": tool_call.function.name,
            "args": tool_call.function.arguments,
            "content": tool_result
        })
    return tool_messages, conversation_updates, round_meta


def build_assistant_message(completion: Any, tool_calls: List[Any], current_thinking: str, model_name: str) -> Dict[str, Any]:
    message = {
        "role": "assistant",
        "content": completion.choices[0].message.content,
        "tool_calls": [{
            "id": tc.id,
            "type": "function",
            "function": {"name": tc.function.name, "arguments": tc.function.arguments}
        } for tc in tool_calls]
    }
    return message


# ---------------- 结果/重建串 ----------------
def rebuild_final_assistant(conversation_history: List[Dict]) -> str:
    """
    把对话历史重建为“单 assistant 串”，规则：
    - 每遇到 assistant.content 追加到串
    - 紧跟其后的所有 tool_call（这轮工具结果）合并为一个 <tool_returns>[...] 追加
    """
    buf: List[str] = []
    i = 0
    n = len(conversation_history)
    while i < n:
        m = conversation_history[i]
        role = m.get("role")
        if role == "assistant":
            buf.append(m.get("content") or "")
            # 聚合后续连续的 tool_call
            j = i + 1
            tool_rets = []
            while j < n and (conversation_history[j].get("role") == "tool_call"):
                tc = conversation_history[j]
                raw_res = tc.get("content", "")
                try:
                    parsed = json.loads(raw_res)  # 工具返回通常是 JSON 字符串
                except Exception:
                    parsed = raw_res
                tool_rets.append({
                    "name": tc.get("name"),
                    "args": tc.get("args"),
                    "result": parsed
                })
                j += 1
            if tool_rets:
                buf.append("<tool_returns>" + json.dumps(tool_rets, ensure_ascii=False) + "</tool_returns>")
            i = j
        else:
            i += 1
    return "\n".join(s for s in buf if s).strip()


def get_last_assistant_output(conversation_history: List[Dict], error_msg: str = "", round_count: int = 0, max_iterations: int = 10) -> str:
    """
    获取最后一次 assistant 输出，如果为空则提供有意义的默认信息
    """
    last = ""
    last_assistant_found = False

    for m in conversation_history:
        if m.get("role") == "assistant":
            last_assistant_found = True
            content = m.get("content") or ""
            if content.strip():  # 如果有实际内容
                last = content
            else:  # 如果内容为空，但有工具调用
                tool_calls = m.get("tool_calls", [])
                if tool_calls:
                    last = f"[工具调用模式] 模型进行了 {len(tool_calls)} 个工具调用，未生成文本回复"
                else:
                    last = "[空回复] 模型未生成任何内容"

    # 如果没有找到任何 assistant 消息
    if not last_assistant_found:
        if error_msg:
            if "最大迭代轮次限制" in error_msg:
                return f"[达到最大迭代次数] 在第 {round_count}/{max_iterations} 轮时达到限制，API 调用可能正常但未完成对话"
            elif "rate limit" in error_msg.lower() or "限流" in error_msg:
                return f"[API 限流错误] {error_msg}"
            else:
                return f"[API 调用失败] {error_msg}"
        else:
            return "[无回复] 未收到任何 assistant 消息"

    return last


def create_inference_result(success: bool, model_name: str, start_time: float,
                            conversation_history: List[Dict], thinking_mode: bool,
                            tools: List[Dict], attempt: int, total_retry_delay: float,
                            completion: Any = None, current_thinking: str = "",
                            error_msg: str = "", round_count: int = 0,
                            messages: List[Dict] = None, iteration_count: int = 0,
                            max_iterations: int = 10,
                            sandbox_mode: str = SANDBOX_MODE_PERSISTENT_TASK,
                            sandbox_rounds: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    total_time = time.time() - start_time
    response_data: Dict[str, Any] = {
        "success": success,
        "model_name": model_name,
        "response_time": round(total_time, 2),
        "timestamp": datetime.now().isoformat(),
        "conversation_history": conversation_history,
        "thinking_enabled": thinking_mode,
        "tools_enabled": bool(tools),
        "retry_count": attempt,
        "retry_delay": total_retry_delay,
        "iteration_count": iteration_count,
        "sandbox_mode": sandbox_mode,
    }
    if sandbox_rounds:
        response_data["sandbox_rounds"] = sandbox_rounds
    if success:
        if completion and hasattr(completion, 'choices') and completion.choices:
            response_text = completion.choices[0].message.content
            response_data["response"] = response_text
            conversation_history.append({
                "role": "assistant",
                "content": response_text,
                "thinking": current_thinking,
                "reasoning_content": current_thinking,
            })
        else:
            response_data["response"] = None
        response_data["error"] = None
        # DeepSeek reasoner / 推理模型：顶层便于检索；多轮工具见 reasoning_turns
        rc = (current_thinking or "").strip() if isinstance(current_thinking, str) else str(current_thinking or "").strip()
        response_data["reasoning_content"] = rc
        response_data["reasoning_turns"] = _reasoning_turns_from_history(conversation_history)
        response_data["tool_calls_count"] = len([m for m in conversation_history if m.get("role") == "tool_call"]) if tools else 0
        # 增强字段：重建最终串 & 最后一轮assistant原文
        response_data["final_model_output"] = rebuild_final_assistant(conversation_history)
        response_data["last_iteration_output"] = get_last_assistant_output(conversation_history, error_msg="", round_count=iteration_count)
    else:
        response_data["response"] = None
        response_data["error"] = error_msg
        response_data["is_rate_limit"] = is_rate_limit_error(error_msg)
        response_data["is_context_length_error"] = is_context_length_error(error_msg)
        response_data["tool_calls_count"] = len([m for m in (messages or []) if m.get("role") == "tool_call"]) if tools else 0
        response_data["last_completed_round"] = round_count - 1 if round_count > 0 else 0
        response_data["reasoning_content"] = ""
        response_data["reasoning_turns"] = _reasoning_turns_from_history(conversation_history)
        # 即使失败，也给出尽量完整的重建/最后一轮
        try:
            response_data["final_model_output"] = rebuild_final_assistant(conversation_history)
            response_data["last_iteration_output"] = get_last_assistant_output(conversation_history, error_msg=error_msg, round_count=round_count, max_iterations=max_iterations)
        except Exception:
            response_data["last_iteration_output"] = f"[处理失败] 无法获取最后输出，错误: {error_msg}"
    return response_data


# ---------------- vLLM 兼容工具调用解析（与 tool_vllm_client_sandbox 对齐） ----------------
RE_TOOL_BLOCK = re.compile(
    r"(?:<tool_calls>(?P<block>[\s\S]*?)</tool_calls>|<tool_call>(?P<block2>[\s\S]*?)</tool_call>)",
    re.IGNORECASE
)


def _normalize_tool_call(call: Dict[str, Any]) -> Dict[str, Any]:
    """统一字段名，支持 tool_vllm_client_sandbox 的格式"""
    normalized = {}
    if "tool_name" in call:
        normalized["tool_name"] = call["tool_name"]
    elif "name" in call:
        normalized["tool_name"] = call["name"]
    if "input_parameters" in call:
        normalized["input_parameters"] = call["input_parameters"]
    elif "arguments" in call:
        normalized["input_parameters"] = call["arguments"]
    else:
        normalized["input_parameters"] = {}
    return normalized


def _find_matching_brace(text: str, start_pos: int) -> int:
    brace_count = 0
    in_string = False
    escape_next = False
    for i in range(start_pos, len(text)):
        char = text[i]
        if escape_next:
            escape_next = False
            continue
        if char == "\\":
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if not in_string:
            if char == "{":
                brace_count += 1
            elif char == "}":
                brace_count -= 1
                if brace_count == 0:
                    return i
    return -1


def _parse_single_tool_call(text: str) -> List[Dict[str, Any]]:
    name_match = re.search(r'"tool_name":\s*"([^"]+)"', text) or re.search(r'"name":\s*"([^"]+)"', text)
    if not name_match:
        return []
    tool_name = name_match.group(1)
    params_match = re.search(r'"input_parameters":\s*(\{.*\})', text, re.DOTALL) or re.search(r'"arguments":\s*(\{.*\})', text, re.DOTALL)
    params = {}
    if params_match:
        params_str = params_match.group(1)
        try:
            params = json.loads(params_str)
        except Exception:
            try:
                import ast
                params = ast.literal_eval(params_str)
            except Exception:
                params = {}
    return [{"tool_name": tool_name, "input_parameters": params}]


def _split_json_objects(text: str) -> List[str]:
    parts = []
    current_part = ""
    brace_count = 0
    in_string = False
    escape_next = False
    for char in text:
        if escape_next:
            current_part += char
            escape_next = False
            continue
        if char == "\\":
            escape_next = True
            current_part += char
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
        if not in_string:
            if char == "{":
                brace_count += 1
            elif char == "}":
                brace_count -= 1
        current_part += char
        if not in_string and brace_count == 0 and current_part.strip():
            if current_part.strip().endswith(","):
                current_part = current_part.rstrip(",").strip()
            parts.append(current_part.strip())
            current_part = ""
    if current_part.strip():
        parts.append(current_part.strip())
    return parts


def _manual_parse_tool_call(text: str) -> List[Dict[str, Any]]:
    result_calls: List[Dict[str, Any]] = []
    if text.strip().startswith("[") and text.strip().endswith("]"):
        try:
            inner_text = text.strip()[1:-1].strip()
            for part in _split_json_objects(inner_text):
                part = part.strip()
                if part.startswith("{") and part.endswith("}"):
                    result_calls.extend(_parse_single_tool_call(part))
            if result_calls:
                return result_calls
        except Exception:
            pass
    for pattern in (r'\{"tool_name":', r'\{"name":'):
        for match in re.finditer(pattern, text):
            start_pos = match.start()
            end_pos = _find_matching_brace(text, start_pos)
            if end_pos != -1:
                full_tool_text = text[start_pos:end_pos + 1]
                parsed_calls = _parse_single_tool_call(full_tool_text)
                result_calls.extend(parsed_calls)
    return result_calls


def parse_vllm_tool_calls(used_output: str) -> List[Dict[str, Any]]:
    """提取 <tool_calls>/<tool_call> 内的 JSON 并规范化"""
    m = RE_TOOL_BLOCK.search(used_output or "")
    if not m:
        return []
    block = (m.group("block") or m.group("block2") or "").strip()
    try:
        obj = json.loads(block)
        calls = obj if isinstance(obj, list) else [obj]
        return [_normalize_tool_call(call) for call in calls]
    except Exception:
        pass
    return _manual_parse_tool_call(block)


# ---------------- 推理主循环 ----------------
def _deepseek_style_reasoning_in_messages(model_name: str) -> bool:
    """与 SimpleInference/traj_generator 一致：DeepSeek 续写时 assistant 需带 reasoning_content 字段（可为空串）。"""
    m = (model_name or "").lower()
    return "deepseek" in m


def handle_tool_call_round(completion: Any, tool_calls: List[Any], current_thinking: str,
                           model_name: str, conversation_history: List[Dict],
                           messages: List[Dict],
                           sandbox_mode: str = SANDBOX_MODE_PERSISTENT_TASK,
                           prewrites: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    # 记录 assistant 消息（带 tool_calls 摘要）
    conversation_history.append({
        "role": "assistant",
        "content": completion.choices[0].message.content,
        "tool_calls": [{
            "id": tc.id, "type": "function",
            "function": {"name": tc.function.name, "arguments": tc.function.arguments}
        } for tc in tool_calls],
        "thinking": current_thinking,
        "reasoning_content": current_thinking,
    })
    # 执行工具
    tool_messages, conversation_updates, round_meta = process_tool_calls(
        tool_calls,
        model_name,
        sandbox_mode=sandbox_mode,
        prewrites=prewrites,
    )
    conversation_history.extend(conversation_updates)
    # 构建 assistant（带 tool_calls）+ tool role 消息，追加进 messages 继续推理
    assistant_message: Dict[str, Any] = {
        "role": "assistant",
        "content": completion.choices[0].message.content,
        "tool_calls": [{
            "id": tc.id, "type": "function",
            "function": {"name": tc.function.name, "arguments": tc.function.arguments}
        } for tc in tool_calls]
    }
    # 与 SimpleInference 一致：DeepSeek 多轮时 assistant 需显式带 reasoning_content（即便为空）
    if _deepseek_style_reasoning_in_messages(model_name) or current_thinking:
        assistant_message["reasoning_content"] = current_thinking or ""
    messages.append(assistant_message)
    messages.extend(tool_messages)
    return round_meta


def handle_retry_logic(error_msg: str, current_round_retry: int, max_retries: int,
                       round_count: int, total_retry_delay: float) -> Tuple[bool, float, int, int]:
    # 检查是否为上下文长度超限错误，如果是则不重试
    if is_context_length_error(error_msg):
        return False, total_retry_delay, round_count, current_round_retry

    is_rate_limit = is_rate_limit_error(error_msg)
    should_retry_round = (current_round_retry < max_retries) or is_rate_limit
    if should_retry_round:
        current_round_retry += 1
        base_delay = 2.0 if is_rate_limit else 1.0
        max_delay = 120.0 if is_rate_limit else 30.0
        delay = exponential_backoff(current_round_retry - 1, base_delay, max_delay)
        total_retry_delay += delay
        time.sleep(delay)
        round_count -= 1  # 重试同一轮
    return should_retry_round, total_retry_delay, round_count, current_round_retry


def chat_with_thinking_toolcall(client: AzureOpenAI | OpenAI, model_name: str, prompt: str,
                                tools: List[Dict[str, Any]], max_retries: int = 3,
                                timeout: int = 60, thinking_mode: bool = True, max_iterations: int = 10,
                                seed: Optional[int] = None,
                                sandbox_mode: str = SANDBOX_MODE_PERSISTENT_TASK,
                                prewrites: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    sandbox_mode = _validate_sandbox_mode(sandbox_mode)
    model_config = load_api_config(model_name)
    # deepseek-reasoner 官方不支持 Function Calling；传 tools 会导致异常或不可预期行为
    effective_tools: List[Dict[str, Any]] = (
        tools if model_config.get("supports_tools", True) else []
    )
    if tools and not effective_tools:
        print(
            f"注意: 模型「{model_name}」在配置中 supports_tools=false（如 deepseek-reasoner 不支持工具），"
            "本次请求不向 API 传递 tools。"
        )
    use_plain_content = bool(
        model_config.get("use_plain_content", False)
        or model_config.get("is_vllm", False)
        or model_config.get("client_type") == "openai"
    )
    use_vllm_toolcall = bool(model_config.get("use_vllm_toolcall_format", False))
    if use_vllm_toolcall:
        use_plain_content = True  # 与 tool_vllm_client_sandbox 对齐
    max_tokens = model_config.get("max_tokens", 16000)
    temperature = model_config.get("temperature", 1.0)
    # 网关上的部署名可与配置键（逻辑名）不同，例如 api.py 中 glm-5 -> glm-5-2025-08-07
    api_model = model_config.get("api_model") or model_name
    api_params: Dict[str, Any] = {
        "model": api_model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        **build_thinking_config(model_name, model_config, thinking_mode)
    }
    if seed is not None and model_config.get("supports_api_seed", True):
        api_params["seed"] = seed
    if effective_tools and not model_config.get("is_ark_bot", False) and not use_vllm_toolcall:
        api_params["tools"] = effective_tools

    start_time = time.time()
    attempt = 0
    total_retry_delay = 0
    round_count = 0
    current_round_retry = 0
    sandbox_rounds: List[Dict[str, Any]] = []

    # 可选 system_prompt，用于补充模型特定的运行说明
    sys_prompt = model_config.get("system_prompt")
    if use_plain_content:
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = [{"role": "user", "content": [{"text": prompt, "type": "text"}]}]
    if sys_prompt:
        messages.insert(0, {"role": "system", "content": sys_prompt})
    conversation_history = [{"role": "user", "content": prompt}]

    while True:
        try:
            round_count += 1

            # 检查是否超过最大迭代轮次
            if round_count > max_iterations:
                return create_inference_result(
                    success=False, model_name=model_name, start_time=start_time,
                    conversation_history=conversation_history, thinking_mode=thinking_mode,
                    tools=effective_tools, attempt=attempt, total_retry_delay=total_retry_delay,
                    error_msg=f"达到最大迭代轮次限制: {max_iterations}", round_count=round_count, messages=messages,
                    iteration_count=round_count, max_iterations=max_iterations,
                    sandbox_mode=sandbox_mode, sandbox_rounds=sandbox_rounds,
                )
            completion = client.chat.completions.create(**api_params, messages=messages)
            current_thinking = extract_thinking_info(completion, model_name)

            if use_vllm_toolcall:
                content = completion.choices[0].message.content or ""
                conversation_history.append({
                    "role": "assistant",
                    "content": content,
                    "thinking": current_thinking,
                    "reasoning_content": current_thinking,
                })
                tool_calls = parse_vllm_tool_calls(content)
                if tool_calls:
                    tool_payloads = []
                    for call in tool_calls:
                        tool_name = call.get("tool_name") or call.get("name")
                        args = call.get("input_parameters") or call.get("arguments") or {}
                        tool_payloads.append({"name": tool_name, "arguments": args})
                    tool_results, round_meta = _dispatch_tool_calls(
                        tool_payloads,
                        sandbox_mode=sandbox_mode,
                        prewrites=prewrites,
                    )
                    if round_meta.get("sandbox_created") or round_meta.get("prewrite_status"):
                        round_meta["round_index"] = round_count
                        sandbox_rounds.append(round_meta)
                    tool_messages = []
                    for call, tool_result in zip(tool_calls, tool_results):
                        tool_name = call.get("tool_name") or call.get("name")
                        args = call.get("input_parameters") or call.get("arguments") or {}
                        conversation_history.append({
                            "role": "tool_call",
                            "name": tool_name,
                            "args": args,
                            "content": tool_result
                        })
                        tool_messages.append({"role": "tool", "content": tool_result})
                    am_v = {"role": "assistant", "content": content}
                    if _deepseek_style_reasoning_in_messages(model_name) or current_thinking:
                        am_v["reasoning_content"] = current_thinking or ""
                    messages.append(am_v)
                    messages.extend(tool_messages)
                    current_round_retry = 0
                    continue

                # 没有工具调用，返回结果
                return create_inference_result(
                    success=True, completion=completion, model_name=model_name,
                    start_time=start_time, conversation_history=conversation_history,
                    thinking_mode=thinking_mode, tools=effective_tools, attempt=attempt,
                    total_retry_delay=total_retry_delay, current_thinking=current_thinking,
                    iteration_count=round_count, max_iterations=max_iterations,
                    sandbox_mode=sandbox_mode, sandbox_rounds=sandbox_rounds,
                )

            if effective_tools and completion.choices[0].message.tool_calls:
                tool_calls = completion.choices[0].message.tool_calls
                round_meta = handle_tool_call_round(
                    completion, tool_calls, current_thinking, model_name,
                    conversation_history, messages,
                    sandbox_mode=sandbox_mode, prewrites=prewrites,
                )
                if round_meta.get("sandbox_created") or round_meta.get("prewrite_status"):
                    round_meta["round_index"] = round_count
                    sandbox_rounds.append(round_meta)
                current_round_retry = 0
                continue

            # 无工具 → 成功结束
            return create_inference_result(
                success=True, completion=completion, model_name=model_name,
                start_time=start_time, conversation_history=conversation_history,
                thinking_mode=thinking_mode, tools=effective_tools, attempt=attempt,
                total_retry_delay=total_retry_delay, current_thinking=current_thinking,
                iteration_count=round_count, max_iterations=max_iterations,
                sandbox_mode=sandbox_mode, sandbox_rounds=sandbox_rounds,
            )

        except Exception as e:
            error_msg = str(e)

            # 1) 限流 / 可重试错误 → 优先走重试
            should_retry_round, total_retry_delay, round_count, current_round_retry = handle_retry_logic(
                error_msg, current_round_retry, max_retries, round_count, total_retry_delay
            )
            if should_retry_round:
                print(f"模型 {model_name} 第 {round_count + 1} 轮第 {current_round_retry} 次尝试，错误: {error_msg}")
                continue

            # 2) 上下文超长 → 不可恢复，直接返回（保留原始错误）
            if is_context_length_error(error_msg):
                return create_inference_result(
                    success=False, model_name=model_name, start_time=start_time,
                    conversation_history=conversation_history, thinking_mode=thinking_mode,
                    tools=effective_tools, attempt=attempt, total_retry_delay=total_retry_delay,
                    error_msg=f"上下文超长: {error_msg}", round_count=round_count, messages=messages,
                    iteration_count=round_count, max_iterations=max_iterations,
                    sandbox_mode=sandbox_mode, sandbox_rounds=sandbox_rounds,
                )

            # 3) 其他不可恢复错误
            return create_inference_result(
                success=False, model_name=model_name, start_time=start_time,
                conversation_history=conversation_history, thinking_mode=thinking_mode,
                tools=effective_tools, attempt=attempt, total_retry_delay=total_retry_delay,
                error_msg=error_msg, round_count=round_count + 1, messages=messages,
                iteration_count=round_count + 1, max_iterations=max_iterations,
                sandbox_mode=sandbox_mode, sandbox_rounds=sandbox_rounds,
            )


def _write_prewrites_to_sandbox(session_id: str, prewrites: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    支持四种来源：
      - {"filename": "a.json", "content": "<文本>"}                -> 文本写入
      - {"filename": "a.json", "content": "https://..."}         -> 沙盒自动下载（text/url）
      - {"filename": "a.bin",  "content": "<base64>", "binary": true} -> 二进制(base64)写入
      - {"filename": "a.docx", "fpath": "/host/path/file", "binary": true} -> 读取本地文件并 base64
    返回每个条目的写入结果摘要，便于排障记录到 result 中。
    """
    results: List[Dict[str, Any]] = []
    for it in prewrites or []:
        fn = it.get("filename")
        if not fn:
            results.append({"filename": None, "ok": False, "err": "missing filename"})
            continue
        if "fpath" in it and isinstance(it["fpath"], str):
            fpath = it["fpath"]
            is_bin = bool(it.get("binary", False))
            fn = it.get("filename");
            if isinstance(fn, str) and fn:
                try:
                    with open(fpath, 'rb') as f:
                        content = f.read()
                        sandbox_write_file(session_id, fn, base64.b64encode(content).decode("ascii"), binary=True)
                        results.append({"filename": fn, "ok": True, "via": "fpath:rb->b64", "binary": True})
                    print(f"📥 写入文件: {fn} ({'binary' if is_bin else 'text/url'})")
                except Exception as we:
                    print(f"⚠️ 写入失败 {fn}: {we}")


    return results


def _strip_file_reference_block(question: str, prewrites: List[Dict[str, Any]]) -> str:
    """
    移除题目末尾的文件提示块，用于“无文件”对照实验。
    常见格式：
      Here is the file:
      xxx.xlsx
    """
    cleaned = (question or "").rstrip()
    filenames = [
        it.get("filename")
        for it in (prewrites or [])
        if isinstance(it.get("filename"), str) and it.get("filename")
    ]

    for filename in filenames:
        stripped = re.sub(
            rf"{re.escape(filename)}[.。]?\s*$",
            "",
            cleaned,
        ).rstrip()
        if stripped != cleaned:
            cleaned = stripped
            cleaned = re.sub(
                r"\s+Here\s+(?:is|are)\s+the\s+[^:\n]+:\s*$",
                "",
                cleaned,
                flags=re.IGNORECASE,
            ).rstrip()

    cleaned = re.sub(
        r"\s+Here\s+(?:is|are)\s+the\s+[^:\n]+:\s*(?:\n[^\n]+)+\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).rstrip()
    return cleaned


def _prepare_infer_item(input_item: Dict[str, Any], no_files: bool = False) -> Dict[str, Any]:
    prepared = input_item.copy()
    if not no_files:
        return prepared

    original_prewrites = prepared.get("prewrites") or []
    original_question = prepared.get("formatted_question", "")
    prepared["formatted_question"] = _strip_file_reference_block(original_question, original_prewrites)
    prepared["prewrites"] = []
    prepared["no_files_baseline"] = True
    prepared["original_formatted_question"] = original_question
    prepared["original_prewrites_count"] = len(original_prewrites)
    return prepared


# ---------------- 并行封装：一题一沙盒 ----------------
def process_single_task(
    task_data: Tuple[int, str, str, Dict[str, Any], AzureOpenAI | OpenAI, List[Dict[str, Any]], int, bool, int, str, Optional[int]],
) -> Dict[str, Any]:
    """
    每个任务按需创建独立沙盒：
    - persistent_task: 有工具或有预写文件时，整题 Create -> 使用 -> Destroy
    - fresh_per_round: 每轮工具调用前临时建 sandbox，并在该轮结束后销毁
    - 否则：直接纯文本推理，不创建 sandbox
    """
    row_idx, model_name, prompt, base_data, client, tools, max_retries, thinking_mode, max_iterations, sandbox_mode, infer_seed = task_data
    sandbox_mode = _validate_sandbox_mode(sandbox_mode)

    has_prewrites = isinstance(base_data.get("prewrites"), list) and bool(base_data["prewrites"])
    need_sandbox = (bool(tools) or has_prewrites) and sandbox_mode == SANDBOX_MODE_PERSISTENT_TASK
    session_id: Optional[str] = None

    if need_sandbox:
        session_id = _create_sandbox_session()
        # 绑定线程上下文，供 tool_utils 取用
        set_session_id(session_id)

    prewrite_status: List[Dict[str, Any]] = []
    try:
        # ✅ 预写文件：兼容旧格式 prewrites（filename + fpath/binary）以及 content/url
        if session_id and isinstance(base_data.get("prewrites"), list):
            prewrite_status = _write_prewrites_to_sandbox(session_id, base_data["prewrites"])

        # 调用对话/工具链
        result = chat_with_thinking_toolcall(
            client, model_name, prompt, tools, max_retries, thinking_mode=thinking_mode, max_iterations=max_iterations,
            seed=infer_seed,
            sandbox_mode=sandbox_mode,
            prewrites=base_data.get("prewrites"),
        )

        # 附加元数据 & 沙盒信息 & 预写结果
        result.update(base_data)
        result['row_idx'] = row_idx
        result['sandbox_created'] = bool(session_id) or bool(result.get("sandbox_rounds"))
        result['session_id'] = session_id
        result['sandbox_mode'] = sandbox_mode
        result['sandbox_round_count'] = len(result.get("sandbox_rounds", []))
        if prewrite_status:
            result['prewrite_status'] = prewrite_status
        return result
    finally:
        if session_id:
            clear_session_id()
            _destroy_sandbox_session(session_id)


def _resolve_output_jsonl_paths(
    *,
    save_results: bool,
    output_dir: str,
    model_name: str,
    avg_of_n: int,
    output_jsonl: Optional[str],
    timestamp: str,
) -> List[Path]:
    """avg_of_n>1 时返回 n 个路径（每轮一个文件）；否则返回单元素列表。不保存时返回空列表。"""
    if not save_results:
        return []
    if avg_of_n > 1:
        paths: List[Path] = []
        if output_jsonl:
            p = Path(output_jsonl)
            for k in range(avg_of_n):
                paths.append(p.parent / f"{p.stem}_run{k}{p.suffix}")
        else:
            name_mid = f"_avg{avg_of_n}_"
            for k in range(avg_of_n):
                paths.append(
                    Path(output_dir) / f"inference_{model_name}{name_mid}{timestamp}_run{k}.jsonl"
                )
        return paths
    if output_jsonl:
        return [Path(output_jsonl)]
    name_mid = "_"
    return [Path(output_dir) / f"inference_{model_name}{name_mid}{timestamp}.jsonl"]


def batch_infer(infer_data: List[Dict[str, Any]], model_name: str,
                base_url: "str | List[str]", api_version: str,
                api_key: str, max_retries: int = 3, max_workers: int = 1,
                delay_between_requests: float = 0.0, thinking_mode: bool = True,
                tool_mode: bool = True, save_results: bool = True,
                output_dir: str = "inference_results", max_iterations: int = 10,
                avg_of_n: int = 1, base_seed: Optional[int] = None,
                output_jsonl: Optional[str] = None,
                no_files: bool = False,
                sandbox_mode: str = SANDBOX_MODE_PERSISTENT_TASK) -> Tuple[List[Dict[str, Any]], List[str]]:
    sandbox_mode = _validate_sandbox_mode(sandbox_mode)

    model_config = load_api_config(model_name)

    # --- 多 endpoint 负载均衡 ---
    if not base_url:
        base_url = model_config.get("azure_endpoint", "")
    if isinstance(base_url, str):
        urls = [base_url] if base_url else [""]
    else:
        urls = list(base_url)
    clients = [build_api_client(u, api_version, api_key, model_config) for u in urls]
    if len(clients) > 1:
        print(f"🔀 多 endpoint 负载均衡: {len(clients)} 个 endpoint，请求将随机分发")

    tools = load_tool_config() if tool_mode else []

    if avg_of_n < 1:
        raise ValueError("avg_of_n 必须 >= 1")
    effective_base: Optional[int] = base_seed

    # 输出（avg_of_n>1 时拆成多个 jsonl，每轮一个文件）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_paths = _resolve_output_jsonl_paths(
        save_results=save_results,
        output_dir=output_dir,
        model_name=model_name,
        avg_of_n=avg_of_n,
        output_jsonl=output_jsonl,
        timestamp=timestamp,
    )
    if save_results:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        if avg_of_n > 1:
            print(f"avg_of_n={avg_of_n}: 分文件保存（每轮一个 jsonl）:")
            for k, p in enumerate(output_paths):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("", encoding="utf-8")
                print(f"  run{k}: {p}")
        else:
            p0 = output_paths[0]
            p0.parent.mkdir(parents=True, exist_ok=True)
            p0.write_text("", encoding="utf-8")
            print(f"结果将保存到: {p0}")

    tasks = []
    # 按轮次轮转提交任务：先铺开所有题的第 1 轮，再进入第 2 轮……
    # 这样在 avg_of_n>1 且 worker 有限时，能更快看到每道题的首个完整结果。
    for k in range(avg_of_n):
        for i, input_item in enumerate(infer_data):
            input_item = _prepare_infer_item(input_item, no_files=no_files)
            prompt = input_item["formatted_question"]
            base_data = input_item.copy()
            base_data["batch_index"] = i
            if avg_of_n > 1:
                base_data["avg_of_n"] = avg_of_n
                base_data["avg_run_index"] = k
            if effective_base is not None:
                infer_seed = effective_base + i * avg_of_n + k
                base_data["infer_seed"] = infer_seed
            else:
                infer_seed = None

            client = random.choice(clients)
            tasks.append((i, model_name, prompt, base_data, client, tools, max_retries, thinking_mode, max_iterations, sandbox_mode, infer_seed))

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {executor.submit(process_single_task, task): task for task in tasks}
        for future in tqdm(as_completed(future_to_task), total=len(tasks), desc="推理进度"):
            try:
                result = future.result()
            except Exception as e:
                task = future_to_task[future]
                bd = task[3]
                result = {
                    "success": False,
                    "error": str(e),
                    "row_idx": task[0],
                    "model_name": task[1],
                    "prompt": task[2],
                    "full_input_data": bd,
                    "timestamp": datetime.now().isoformat(),
                    "avg_run_index": bd.get("avg_run_index", 0),
                    "sandbox_mode": task[9],
                }
            results.append(result)

            if save_results and output_paths:
                ri = int(result.get("avg_run_index", 0))
                if avg_of_n > 1:
                    if ri < 0 or ri >= len(output_paths):
                        ri = 0
                    out_p = output_paths[ri]
                else:
                    out_p = output_paths[0]
                with open(out_p, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')

            if delay_between_requests and delay_between_requests > 0:
                time.sleep(delay_between_requests)

    results.sort(key=lambda x: (x.get('row_idx', 0), x.get('avg_run_index', 0)))
    out_strs = [str(p) for p in output_paths]
    return results, out_strs


def batch_infer_from_file(input_path: str,
                          model_name: str,
                          base_url: "str | List[str]",
                          api_version: str,
                          api_key: str,
                          max_retries: int = 3,
                          max_workers: int = 8,
                          delay_between_requests: float = 0.0,
                          thinking_mode: bool = True,
                          tool_mode: bool = True,
                          save_results: bool = True,
                          output_dir: str = "inference_results",
                          max_iterations: int = 10,
                          avg_of_n: int = 1,
                          base_seed: Optional[int] = None,
                          output_jsonl: Optional[str] = None,
                          no_files: bool = False,
                          sandbox_mode: str = SANDBOX_MODE_PERSISTENT_TASK) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    从 JSON/JSONL 文件加载题目，批量推理。
    支持输入格式：
      - JSON array: [ {task_id, level, formatted_question, prewrites, answer}, ... ]
      - JSON object: {task_id, level, formatted_question, prewrites, answer}
      - JSONL: 每行一个 JSON 对象

    返回 (results, output_jsonl_paths)：后者为写入的 jsonl 路径列表；
    avg_of_n>1 时为 n 个文件路径，否则为单元素列表；未保存时为空列表。
    """
    # 1) 读取输入
    data: List[Dict[str, Any]] = []
    if input_path.endswith(".jsonl"):
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data.append(json.loads(line))
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
            if isinstance(obj, list):
                data = obj
            elif isinstance(obj, dict):
                data = [obj]
            else:
                raise ValueError("输入 JSON 必须是对象或数组")

    print(f"✅ 从 {input_path} 加载 {len(data)} 道题")

    # 2) 调用原有 batch_infer
    return batch_infer(
        infer_data=data,
        model_name=model_name,
        base_url=base_url,
        api_version=api_version,
        api_key=api_key,
        max_retries=max_retries,
        max_workers=max_workers,
        delay_between_requests=delay_between_requests,
        thinking_mode=thinking_mode,
        tool_mode=tool_mode,
        save_results=save_results,
        output_dir=output_dir,
        max_iterations=max_iterations,
        avg_of_n=avg_of_n,
        base_seed=base_seed,
        output_jsonl=output_jsonl,
        no_files=no_files,
        sandbox_mode=sandbox_mode,
    )


if __name__ == "__main__":
    # 命令行参数解析
    parser = argparse.ArgumentParser(description="批量推理脚本")
    parser.add_argument("--input", "-i", type=str, default="./benchmark.json", help="输入文件路径 (JSON/JSONL)")
    parser.add_argument("--output", "-o", type=str, default="./outputs", help="输出目录路径")
    parser.add_argument("--max_workers", type=int, default=8, help="最大并发数 (默认: 3)")
    parser.add_argument("--max_retries", type=int, default=10, help="最大重试次数 (默认: 10)")
    parser.add_argument("--delay", type=float, default=2.0, help="请求间隔延迟(秒) (默认: 2.0)")
    parser.add_argument("--max_iterations", type=int, default=15, help="最大迭代轮次 (默认: 15)")
    parser.add_argument(
        "--avg_of_n",
        type=int,
        default=1,
        help="每道题重复推理次数 n；>1 时每次使用不同 seed（infer_seed = base_seed + i*n + k）。默认 1",
    )
    parser.add_argument(
        "--base_seed",
        type=int,
        default=None,
        help="随机种子起点。avg_of_n>1 时与题号、轮次组合成唯一 seed；avg_of_n=1 且指定时则为每题 seed=base_seed+行号。未指定且 avg_of_n>1 时内部随机生成",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default=None,
        help="指定推理结果 jsonl 的完整路径；不指定则在输出目录下按时间戳自动生成",
    )
    parser.add_argument(
        "--no_tools",
        action="store_true",
        help="关闭工具调用（默认开启工具；models_config 里也可设 tool_mode，本开关为强制关）",
    )
    parser.add_argument(
        "--tools",
        dest="force_tools",
        action="store_true",
        help="强制开启工具调用（覆盖 models_config 中 tool_mode: false）",
    )
    parser.add_argument(
        "--no_files",
        action="store_true",
        help="不向 sandbox 预写文件，并从题目中去掉文件提示块；该模式同时强制关闭工具",
    )
    parser.add_argument(
        "--sandbox_mode",
        choices=sorted(VALID_SANDBOX_MODES),
        default=SANDBOX_MODE_PERSISTENT_TASK,
        help="sandbox 生命周期：persistent_task=整题持久化，fresh_per_round=每轮工具调用前重建",
    )
    parser.add_argument("--models_config", type=str, default="", help="模型配置 JSON 文件路径或 JSON 字符串；留空使用公开示例配置")

    args = parser.parse_args()

    # 加载模型配置
    if args.models_config:
        # 尝试作为文件路径读取
        if os.path.exists(args.models_config):
            with open(args.models_config, 'r', encoding='utf-8') as f:
                test_config_list = json.load(f)
            print(f"✅ 从文件加载模型配置: {args.models_config}")
        else:
            # 尝试作为JSON字符串解析
            try:
                test_config_list = json.loads(args.models_config)
                print(f"✅ 从JSON字符串加载模型配置")
            except json.JSONDecodeError as e:
                print(f"❌ 模型配置解析失败: {e}")
                raise
    else:
        # 使用默认硬编码配置
        test_config_list = [
            # {
            #     "model_name": "gemini-2.5-pro-preview-05-06",
            #     "thinking_mode": True,
            #     "tool_mode": True,
            # },
            # {
            #     "model_name": "gpt-4.1-2025-04-14",
            #     "thinking_mode": False,
            #     "tool_mode": True,
            # },
            # {
            #     "model_name": "gpt-oss-120b",
            #     "thinking_mode": True,
            #     "tool_mode": True,
            # }
            # {
            #     "model_name": "grok-3",
            #     "thinking_mode": True,
            #     "tool_mode": True,
            # }
            # {
            #     "model_name": "gpt-5-mini-2025-08-07",
            #     "thinking_mode": False,
            #     "tool_mode": True,
            # }
            # {
            #     "model_name": "o3-2025-04-16",
            #     "thinking_mode": False,
            #     "tool_mode": True,
            # }
            {
                "model_name": "deepseek-reasoner",
                "thinking_mode": True,
                "tool_mode": True,
            },
            # {
            #     "model_name": "gpt-5-2025-08-07",
            #     "thinking_mode": False,
            #     "tool_mode": True,
            # },
            # {
            #     "model_name": "gpt-4.1-mini-2025-04-14",
            #     "thinking_mode": False,
            #     "tool_mode": True,
            # },
            # {
            #     "model_name": "o3-2025-04-16",
            #     "thinking_mode": False,
            #     "tool_mode": True,
            # },
        ]

    input_path = args.input
    output_dir = args.output

    for config in test_config_list:
        model_name = config["model_name"]
        model_config = load_api_config(model_name)
        base_url = model_config.get("azure_endpoint", "")
        api_key = model_config.get("api_key", "")
        api_version = model_config.get("api_version", "2024-03-01-preview")

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        if getattr(args, "no_files", False):
            tool_mode = False
        elif getattr(args, "force_tools", False):
            tool_mode = True
        elif getattr(args, "no_tools", False):
            tool_mode = False
        else:
            tool_mode = config.get("tool_mode", True)

        results, output_jsonl_paths = batch_infer_from_file(
            input_path=input_path,
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            api_version=api_version,
            max_retries=args.max_retries,
            max_workers=args.max_workers,
            delay_between_requests=args.delay,
            thinking_mode=config.get("thinking_mode", True),
            tool_mode=tool_mode,
            save_results=True,
            output_dir=output_dir,
            max_iterations=args.max_iterations,
            avg_of_n=args.avg_of_n,
            base_seed=args.base_seed,
            output_jsonl=args.output_jsonl,
            no_files=args.no_files,
            sandbox_mode=args.sandbox_mode,
        )
        if output_jsonl_paths:
            print("输出文件:", output_jsonl_paths)


    print("结果：")
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
        print("-" * 80)

    # 全部推理完成后输出总结信息
    print("\n" + "="*80)
    print("🎯 推理任务完成总结")
    print("="*80)
    print(f"📁 输入文件路径: {input_path}")
    print(f"📁 输出文件路径: {output_dir}")
    print(f"🤖 使用的模型: {', '.join([config['model_name'] for config in test_config_list])}")
    n_out = len(results) if "results" in locals() else 0
    print(f"📊 总输出条数: {n_out}" + (f"（每题 avg_of_n={args.avg_of_n}，约 {n_out // args.avg_of_n if args.avg_of_n else 0} 道题）" if getattr(args, "avg_of_n", 1) > 1 else ""))
    print(f"⏰ 完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
