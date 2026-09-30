from openai import AzureOpenAI, OpenAI
import pandas as pd
import openai
import numpy as np
import os
import time
from tqdm import tqdm
import click
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import requests

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()  # 读取 .env
except:
    print("Warning: python-dotenv not installed. Install with: pip install python-dotenv")

def get_api_keys_from_env(prefix):
    """从环境变量中获取API密钥列表"""
    keys = []
    i = 1
    while True:
        key = os.getenv(f"{prefix}_API_KEY_{i}" if i > 1 else f"{prefix}_API_KEY")
        if key is None:
            break
        keys.append(key)
        i += 1
    return keys

config = {
    "o3": {
        "api_keys": get_api_keys_from_env("O3"),
        "api_version": "2024-03-01-preview",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "o3-2025-04-16",
        "max_tokens": 16384,
        "max_workers": 4,
    },
    "o4-mini": {
        "api_keys": get_api_keys_from_env("O4_MINI"),
        "api_version": "",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "o4-mini-2025-04-16",
        "max_tokens": 16384,
        "max_workers": 64,
    },
    "gpt4o": {
        "api_keys": get_api_keys_from_env("GPT4O"),
        "api_version": "",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "gpt-4o-2024-11-20",
        "max_tokens": 8192,
        "max_workers": 64,
    },
    "gpt4.1": {
        "api_keys": get_api_keys_from_env("GPT4_1"),
        "api_version": "gpt-4.1-2025-04-14",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "gpt-4.1-2025-04-14",
        "max_tokens": 16384,
        "max_workers": 64,
    },
    "qwen2.5-7b": {
        "api_keys": get_api_keys_from_env("QWEN25_7B"),
        "api_version": "",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "openai_qwen2.5-7b-instruct",
        "max_tokens": 8192,
        "max_workers": 16,
    },

    "gpt5": {
        "api_keys": get_api_keys_from_env("GPT5"),
        "api_version": "",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "gpt-5-2025-08-07",
        "max_tokens": 32768,
        "max_workers": 64,
    },
    "gpt5-chat": {
        "api_keys": get_api_keys_from_env("GPT5"),
        "api_version": "",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "gpt-5-chat-2025-08-07",
        "max_tokens": 4096,
        "max_workers": 64,
    },
    "gpt5-mini": {
        "api_keys": get_api_keys_from_env("GPT5"),
        "api_version": "",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "gpt-5-mini-2025-08-07",
        "max_tokens": 16384,
        "max_workers": 64,
    },
    "gemini": {
        "api_keys": get_api_keys_from_env("GEMINI"),
        "api_version": "2024-03-01-preview",
        "base_url": os.getenv("GEMINI_BASE_URL", ""),
        "model_name": "gemini-1.5-pro-002",
        "max_tokens": 4096,
        "max_workers": 8,
    },
    "gemini-2.0": {
        "api_keys": get_api_keys_from_env("GEMINI_2_0"),
        "api_version": "",
        "base_url": os.getenv("GEMINI_BASE_URL", "") + "?ak=",
        "model_name": "gemini-2.0-flash-001",
        "max_tokens": 8000,
        "max_workers": 8,
    },
    "gemini-2.5-pro": {
        "api_keys": get_api_keys_from_env("GEMINI_2_5_PRO"),
        "api_version": "",
        "base_url": os.getenv("GEMINI_BASE_URL", "") + "?ak=",
        "model_name": "gemini-2.5-pro-preview-05-06",
        "max_tokens": 8000,
        "max_workers": 8,
    },
    "gpt-oss-120b": {
        "api_keys": get_api_keys_from_env("GPT_OSS"),
        "api_version": "",
        "base_url": os.getenv("OPENAI_BASE_URL", ""),
        "model_name": "gpt-oss-120b",
        "max_tokens": 32768,
        "max_workers": 64,
    },
    # DeepSeek 官方 OpenAI 兼容（公网可访问，推荐作为评判/推理的默认选择）
    # 设置环境变量：export DEEPSEEK_API_KEY=sk-...
    "deepseek-reasoner": {
        "api_keys": [k for k in [os.getenv("DEEPSEEK_API_KEY", "").strip()] if k],
        "api_version": "",
        "base_url": "https://api.deepseek.com",
        "model_name": "deepseek-reasoner",
        "max_tokens": 32768,
        "max_workers": 64,
    },
    "deepseek-chat": {
        "api_keys": [k for k in [os.getenv("DEEPSEEK_API_KEY", "").strip()] if k],
        "api_version": "",
        "base_url": "https://api.deepseek.com",
        "model_name": "deepseek-chat",
        "max_tokens": 8192,
        "max_workers": 64,
    },
}
deepseek_official_models = ["deepseek-reasoner", "deepseek-chat"]  # DeepSeek 官方 API（OpenAI 兼容）
reasoning_models = ["deepseek-reasoner"]
websearch_models = ["gemini-2.0", "gemini-2.5-pro"]  # 支持联网的模型

class LLMClient:
    def __init__(self, model="gpt4o"):
        self.conf = config[model]
        self.model = model
        api_keys = self.conf["api_keys"]
        if model in websearch_models:
            self.clients = [{
                "url": self.conf["base_url"] + api_key,
            } for api_key in api_keys]
        elif model in deepseek_official_models:
            self.clients = [
                OpenAI(api_key=api_key, base_url=self.conf["base_url"])
                for api_key in api_keys
            ]
        else:
            self.clients = [
                AzureOpenAI(
                    api_key=api_key,
                    api_version=self.conf["api_version"],
                    azure_endpoint=self.conf["base_url"],
                )
                for api_key in api_keys
            ]

    def call_openai_api_with_retry(self, messages, max_retries=5, delay=1):
        retries = 0
        while retries < max_retries:
            try:
                client = np.random.choice(self.clients)
                if self.model in websearch_models:
                    response = requests.post(
                        url=client["url"],
                        json={
                            "model": self.conf["model_name"],
                            "messages": messages,
                            "tools": [{"type": "google_search"}]
                        },
                        headers={"Content-Type": "application/json"}
                    )
                else:
                    response = client.chat.completions.create(
                        model=self.conf["model_name"], messages=messages, max_tokens=self.conf["max_tokens"])
                return response
            except openai.OpenAIError as e:
                print(f"OpenAI error occurred: {e}")
            except Exception as e:
                print(f"An error occurred: {e}")
            retries += 1
            _delay = delay + np.random.randint(5) * delay
            print(f"Retrying... ({retries}/{max_retries}), sleep: {_delay}s")
            time.sleep(_delay)
        raise Exception("API call failed after maximum retries")

    def chat(self, system_prompt, prompt):
        messages = []
        if len(system_prompt) > 0:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            response = self.call_openai_api_with_retry(messages)
            if self.model in websearch_models:
                return response.json()["choices"][0]["message"]["content"].strip()
            elif self.model in reasoning_models:
                return {"reasoning_content": response.choices[0].message.reasoning_content.strip(), "content": response.choices[0].message.content.strip()}
            else:
                return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Final error: {e}")
            if self.model in reasoning_models:
                return {"reasoning_content": "", "content": ""}
            else:
                return ""

    def chat_vlm(self, system_prompt, prompt, file_paths):
        contents = []
        if isinstance(prompt, str) and len(prompt) > 0:
            contents.append({"type": "text", "text": prompt})
        # 将每个文件作为 data URL 附件（支持 pdf 与图片）
        import base64, mimetypes
        attachments = []
        for p in (file_paths or []):
            try:
                mime, _ = mimetypes.guess_type(p)
                if not mime:
                    # 默认按图片处理
                    mime = "image/png"
                with open(p, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                attachments.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"}
                })
            except Exception as _:
                continue
        if attachments:
            contents.extend(attachments)

        messages = []
        if isinstance(system_prompt, str) and len(system_prompt) > 0:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": contents})

        try:
            # 走与 chat 相同的重试逻辑，但传入多模态消息
            response = self.call_openai_api_with_retry(messages)
            if self.model in websearch_models:
                return response.json()["choices"][0]["message"]["content"].strip()
            elif self.model in reasoning_models:
                return {"reasoning_content": response.choices[0].message.reasoning_content.strip(),
                        "content": response.choices[0].message.content.strip()}
            else:
                return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Final error (vlm): {e}")
            if self.model in reasoning_models:
                return {"reasoning_content": "", "content": ""}
            else:
                return ""

def process_item(item, annotator, n_outputs=1):
    outputs = []
    for i in range(n_outputs):
        if "cook_prompt" in item:
            prompt = item["cook_prompt"]
        else:
            prompt = item["prompt"]
        outputs.append(annotator.chat(item.get("system_prompt", ""), prompt))
    if len(outputs) == 1:
        item["output"] = outputs[0]
    else:
        item["output"] = outputs
    return item

def main(input_path, output_path, n_outputs=1, n_sample=-1, max_workers=0, model="gpt4o"):
    df = pd.read_parquet(input_path)
    data = df.to_dict("records")
    if n_sample > 0 and n_sample < len(data):
        data = data[:n_sample]
    annotator = LLMClient(model=model)
    if max_workers == 0:
        max_workers = config[model]["max_workers"]
    print(f"total: {len(data)}({len(df)}), max_workers: {max_workers}")
    results = []
    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, item in enumerate(data):
            futures.append(executor.submit(process_item, item, annotator, n_outputs))
        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            if result:
                results.append(result)
                if len(results) % 10 == 0 and len(results) < 100:
                    print(result["output"])
                # Save intermediate results every n items
                if len(results) % 10000 == 0:
                    pd.DataFrame(results).to_parquet(output_path)
    # Save final results
    pd.DataFrame(results).to_parquet(output_path)

def batch_cook(df_in, n_outputs=1, n_sample=-1, max_workers=0, model="gpt4o"):
    df = df_in
    data = df.to_dict("records")
    if n_sample > 0 and n_sample < len(data):
        data = data[:n_sample]
    annotator = LLMClient(model=model)
    if max_workers == 0:
        max_workers = config[model]["max_workers"]
    print(f"total: {len(data)}({len(df)}), max_workers: {max_workers}")
    results = []
    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, item in enumerate(data):
            futures.append(executor.submit(process_item, item, annotator, n_outputs))
        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            if result:
                results.append(result)
    # Save final results
    # return pd.DataFrame(results)
    return results




@click.command()
@click.option("-i", "--input-file")
@click.option("-o", "--output-file")
@click.option("-n", "--n_outputs", default=1, show_default=True)
@click.option("-s", "--n_sample", default=-1, show_default=True)
@click.option("-w", "--max_workers", default=0, show_default=True)
@click.option("-m", "--model", default="gpt4o", show_default=True)
def process(input_file, output_file, n_outputs, n_sample, max_workers, model):
    main(input_file, output_file, n_outputs, n_sample, max_workers, model)
    click.echo("Processing complete!")

if __name__ == "__main__":
    all_data = pd.read_parquet(input_file)
    outputs = batch_cook(all_data, model="r1", n_outputs=1)
    print(outputs[0].keys())
    print(f"out_file: {out_file}")
    pd.DataFrame(outputs).to_parquet(out_file)
