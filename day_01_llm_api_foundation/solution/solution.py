"""
Day 1 — LLM API Foundation
AICB-P1: AI Practical Competency Program, Phase 1

Instructions:
    1. Fill in every section marked with TODO.
    2. Do NOT change function signatures.
    3. Copy this file to solution/solution.py when done.
    4. Run: pytest tests/ -v
"""

import os
import time
from typing import Any, Callable
from dotenv import load_dotenv

# ===========================================================================
# MOCK API CHO MÔI TRƯỜNG TEST (CHẠY KHÔNG CẦN API KEY)
# ===========================================================================
class MockDelta:
    def __init__(self, content):
        self.content = content

class MockMessage:
    def __init__(self, content):
        self.content = content

class MockChoice:
    def __init__(self, content, is_stream):
        if is_stream:
            self.delta = MockDelta(content)
        else:
            self.message = MockMessage(content)

class MockResponse:
    def __init__(self, content, is_stream=False):
        self.choices = [MockChoice(content, is_stream)]

class MockCompletions:
    def create(self, model, messages, temperature=0.7, top_p=0.9, max_tokens=256, stream=False):
        time.sleep(0.3)  # Giả lập độ trễ (latency)
        if stream:
            def generate():
                for word in ["Đây ", "là ", "phản ", "hồi ", "từ ", "môi ", "trường ", "test."]:
                    time.sleep(0.1)
                    yield MockResponse(word, is_stream=True)
            return generate()
        else:
            return MockResponse(f"Phản hồi giả lập từ model: {model}", is_stream=False)

class MockChat:
    def __init__(self):
        self.completions = MockCompletions()

class MockOpenAI:
    def __init__(self, api_key=None):
        self.api_key = api_key
        self.chat = MockChat()

# ===========================================================================
# KHỞI TẠO CLIENT & BIẾN MÔI TRƯỜNG
# ===========================================================================
load_dotenv()
api_key_env = os.getenv("OPENAI_API_KEY")

import openai

if not api_key_env or api_key_env.strip() == "":
    openai.OpenAI = MockOpenAI  # Dùng class giả lập

# ---------------------------------------------------------------------------
# Estimated costs per 1K OUTPUT tokens (USD)
# ---------------------------------------------------------------------------
COST_PER_1K_OUTPUT_TOKENS = {
    "gpt-4o": 0.010,
    "gpt-4o-mini": 0.0006,
}

OPENAI_MODEL = "gpt-4o"
OPENAI_MINI_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Task 1 — Call GPT-4o
# ---------------------------------------------------------------------------
def call_openai(
    prompt: str,
    model: str = OPENAI_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", "mock-key"))
    
    start_time = time.time()
    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}], 
        temperature=temperature, 
        top_p=top_p, 
        max_tokens=max_tokens
    )
    end_time = time.time()
    
    latency = end_time - start_time
    response_text = response.choices[0].message.content
    return response_text, latency

# ---------------------------------------------------------------------------
# Task 2 — Call GPT-4o-mini
# ---------------------------------------------------------------------------
def call_openai_mini(
    prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    return call_openai(
        prompt=prompt, 
        model=OPENAI_MINI_MODEL, 
        temperature=temperature, 
        top_p=top_p, 
        max_tokens=max_tokens
    )

# ---------------------------------------------------------------------------
# Task 3 — Compare GPT-4o vs GPT-4o-mini
# ---------------------------------------------------------------------------
def compare_models(prompt: str) -> dict:
    gpt4o_response, gpt4o_latency = call_openai(prompt)
    mini_response, mini_latency = call_openai_mini(prompt)
    
    word_count = len(gpt4o_response.split())
    estimate_tokens = word_count / 0.75
    gpt4o_cost_estimate = (estimate_tokens / 1000) * COST_PER_1K_OUTPUT_TOKENS["gpt-4o"]
    
    return {
        "gpt4o_response": gpt4o_response,
        "mini_response": mini_response,
        "gpt4o_latency": gpt4o_latency,
        "mini_latency": mini_latency,
        "gpt4o_cost_estimate": gpt4o_cost_estimate,
    }

# ---------------------------------------------------------------------------
# Task 4 — Streaming chatbot with conversation history
# ---------------------------------------------------------------------------
def streaming_chatbot() -> None:
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", "mock-key"))
    history = []
    
    print("Welcome! (Type 'quit' or 'exit' to end)")
    print("-" * 50)

    while True:
        user_input = input("\nYou: ")
        
        if user_input.strip().lower() in ['quit', 'exit']:
            print("Exiting chatbot. Goodbye!")
            break
            
        history.append({"role": "user", "content": user_input})
        
        print("Assistant: ", end="")
        assistant_reply = ""
        
        try:
            stream = client.chat.completions.create(
                model=OPENAI_MODEL, 
                messages=history,
                stream=True
            )
            
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                print(delta, end="", flush=True)
                assistant_reply += delta
                
            print()
            
            history.append({"role": "assistant", "content": assistant_reply})
            history = history[-6:] # Giữ 3 lượt trò chuyện (3 user + 3 assistant)
            
        except Exception as e:
            print(f"\n[Error]: {e}")

# ---------------------------------------------------------------------------
# Bonus Task A — Retry with exponential backoff
# ---------------------------------------------------------------------------
def retry_with_backoff(
    fn: Callable,
    max_retries: int = 3,
    base_delay: float = 0.1,
) -> Any:
    last_exception = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_exception = e
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                print(f"Attempt {attempt + 1} failed with error: {e}. Retrying in {delay:.2f} seconds...")
                time.sleep(delay)
            else:
                print(f"All {max_retries} retries failed.")
                
    raise last_exception

# ---------------------------------------------------------------------------
# Bonus Task B — Batch compare
# ---------------------------------------------------------------------------
def batch_compare(prompts: list[str]) -> list[dict]:
    results = []
    for prompt in prompts:
        comparision_result = compare_models(prompt)
        comparision_result['prompt'] = prompt
        results.append(comparision_result)
    return results

# ---------------------------------------------------------------------------
# Bonus Task C — Format comparison table
# ---------------------------------------------------------------------------
def format_comparison_table(results: list[dict]) -> str:
    def truncate(text, max_length=40):
        clean_text = str(text).replace("\n", " ")
        if len(clean_text) > max_length:
            return clean_text[:max_length - 3] + "..."
        return clean_text
        
    col_w = 40
    lat_w = 15
    header = (
        f"| {'Prompt':<{col_w}} "
        f"| {'GPT-4o Response':<{col_w}} "
        f"| {'Mini Response':<{col_w}} "
        f"| {'GPT-4o Latency':<{lat_w}} "
        f"| {'Mini Latency':<{lat_w}} |"
    )    
    seperator = "-" * len(header)
    table_lines = [seperator, header, seperator]
    
    for row in results:
        prompt_str = truncate(row.get('prompt', ""))
        gpt4o_str = truncate(row.get("gpt4o_response", ""))
        mini_str = truncate(row.get("mini_response", ""))        
        gpt4o_lat = f"{row.get('gpt4o_latency', 0):.2f}s"
        mini_lat = f"{row.get('mini_latency', 0):.2f}s"
        
        row_str = (
            f"| {prompt_str:<{col_w}} "
            f"| {gpt4o_str:<{col_w}} "
            f"| {mini_str:<{col_w}} "
            f"| {gpt4o_lat:<{lat_w}} "
            f"| {mini_lat:<{lat_w}} |"
        )
        table_lines.append(row_str)
        
    table_lines.append(seperator)
    return "\n".join(table_lines)

# ---------------------------------------------------------------------------
# Entry point for manual testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Testing Task 2: Mini Test ===")
    print("Mini Test:", call_openai_mini("Hi, what model are you?"))
    print("\n")

    print("=== Testing Task 3 & Bonus B/C: Compare Models ===")
    test_prompts = [
        "Explain the difference between temperature and top_p in one sentence.",
        "What is the capital of Vietnam?"
    ]
    batch_results = batch_compare(test_prompts)
    print(format_comparison_table(batch_results))

    print("\n=== Starting Task 4: Chatbot ===")
    streaming_chatbot()