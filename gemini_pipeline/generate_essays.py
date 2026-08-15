#!/usr/bin/env python3
import argparse
import csv
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

INPUT_CSV = os.path.join(os.path.dirname(__file__), "500_admissions_prompts.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "ai_admissions_essays.csv")
LOG_FILE = os.path.join(os.path.dirname(__file__), "generation_log.txt")
MODEL_NAME = "gemini-flash-lite-latest"
LABEL = "AI"
PROMPT_INSTRUCTION = (
    "Write an original college admissions essay responding to the given prompt.\n\n"
    "Requirements:\n"
    "- Approximately 400–650 words.\n"
    "- Sound like a realistic college applicant.\n"
    "- Use concrete experiences and specific details.\n"
    "- Be personal and natural rather than generic.\n"
    "- Vary sentence lengths naturally.\n"
    "- Use varied vocabulary and sentence structures.\n"
    "- Do not mention AI or language models.\n"
    "- Do not explain the writing process.\n"
    "- Return only the essay."
)


_log_lock = threading.Lock()
_write_lock = threading.Lock()


def log_event(prompt_id: Any, status: str, message: str = ""):
    ts = datetime.utcnow().isoformat() + "Z"
    line = f"{ts}\t{prompt_id}\t{status}\t{message}\n"
    with _log_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)


def safe_extract_text(resp: Any) -> Optional[str]:
    """Attempt to extract generated text from a variety of SDK response shapes."""
    if resp is None:
        return None
    # If it's already a string
    if isinstance(resp, str):
        return resp
    # Common shapes
    candidates = []
    if isinstance(resp, dict):
        candidates.append(resp.get("text"))
        candidates.append(resp.get("output"))
        candidates.append(resp.get("content"))
        candidates.append(resp.get("generations"))
    # Attribute access
    for attr in ("text", "output", "content", "generations", "result"):
        val = getattr(resp, attr, None)
        if val:
            candidates.append(val)
    # Flatten candidates and try to find a plausible string
    def find_string(obj):
        if obj is None:
            return None
        if isinstance(obj, str):
            return obj
        if isinstance(obj, list) or isinstance(obj, tuple):
            for item in obj:
                s = find_string(item)
                if s:
                    return s
        if isinstance(obj, dict):
            for k in ("text", "content", "output"):
                if k in obj and isinstance(obj[k], str):
                    return obj[k]
            for v in obj.values():
                s = find_string(v)
                if s:
                    return s
        # Fallback to repr
        return None

    for c in candidates:
        s = find_string(c)
        if s:
            return s
    # As a last resort, try str(resp)
    try:
        s = str(resp)
        if s and len(s) > 0:
            return s
    except Exception:
        pass
    return None


class GeminiClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = None
        self._init_sdk()

    def _init_sdk(self):
        # requirements.txt pins 'google-genai', imported as `from google import genai`.
        # Let real init errors (bad key format, missing package) propagate instead of
        # being swallowed by a multi-SDK fallback chain.
        from google import genai

        self.client = genai.Client(api_key=self.api_key)
        self._caller = self._call_google_genai_client
        try:
            self._discover_models()
        except Exception:
            pass

    def _call_google_genai_client(self, model: str, prompt: str, **kwargs):
        # The google.genai Client exposes model helpers under `client.models`.
        # Use `generate_content` which returns an object with `.text`.
        if hasattr(self.client, "models") and hasattr(self.client.models, "generate_content"):
            return self.client.models.generate_content(model=model, contents=prompt, **kwargs), model
        # Fallback: try a generic generate if present
        if hasattr(self.client, "generate"):
            return self.client.generate(model=model, prompt=prompt, **kwargs), model
        raise RuntimeError("Client does not expose a supported generate API")

    def _call_generic_generate(self, model: str, prompt: str, **kwargs):
        # Some SDKs use generate(model=..., input=...) or generate_text
        if hasattr(self.client, "generate"):
            try:
                return self.client.generate(model=model, prompt=prompt, **kwargs), model
            except TypeError:
                return self.client.generate(model=model, input=prompt, **kwargs), model
        if hasattr(self.client, "generate_text"):
            return self.client.generate_text(model=model, prompt=prompt, **kwargs), model
        if hasattr(self.client, "generate_message"):
            return self.client.generate_message(model=model, prompt=prompt, **kwargs), model
        raise RuntimeError("SDK does not expose a recognized generate method")

    def generate(self, model: str, prompt: str, **kwargs):
        # Try primary model, on NOT_FOUND try to discover available gemini models and retry once.
        try:
            resp, used_model = self._caller(model=model, prompt=prompt, **kwargs)
            return resp, used_model
        except Exception as e:
            msg = str(e)
            if "NOT_FOUND" in msg or "not available" in msg or "404" in msg:
                # attempt to list models and pick an alternative gemini model
                try:
                    candidates = []
                    if hasattr(self.client, "models") and hasattr(self.client.models, "list"):
                        for m in self.client.models.list():
                            # model object may have 'name' or 'id' or 'model' or display_name
                            mid = None
                            if hasattr(m, 'name'):
                                mid = getattr(m, 'name')
                            elif hasattr(m, 'id'):
                                mid = getattr(m, 'id')
                            elif hasattr(m, 'model'):
                                mid = getattr(m, 'model')
                            elif hasattr(m, 'display_name'):
                                mid = getattr(m, 'display_name')
                            elif isinstance(m, str):
                                mid = m
                            if mid:
                                candidates.append(str(mid))
                    # prefer flash/lite gemini variants — they're the ones actually
                    # available on free-tier/new keys (pro-tier models 404 there)
                    alt = None
                    gemini_candidates = [c for c in candidates if 'gemini' in c.lower()]
                    for c in gemini_candidates:
                        if 'flash' in c.lower():
                            alt = c
                            break
                    if not alt and gemini_candidates:
                        alt = gemini_candidates[0]
                    if not alt and candidates:
                        alt = candidates[0]
                    if alt:
                        try:
                            resp, used_model = self._caller(model=alt, prompt=prompt, **kwargs)
                            return resp, used_model
                        except Exception:
                            pass
                except Exception:
                    pass
            raise

    def _discover_models(self):
        """Populate self.available_models and self.default_model based on API listing."""
        candidates = []
        if hasattr(self.client, "models") and hasattr(self.client.models, "list"):
            try:
                for m in self.client.models.list():
                    mid = None
                    for attr in ('name', 'id', 'model', 'display_name'):
                        try:
                            if hasattr(m, attr):
                                val = getattr(m, attr)
                                if val:
                                    mid = val
                                    break
                        except Exception:
                            continue
                    if not mid:
                        try:
                            mid = str(m)
                        except Exception:
                            mid = None
                    if mid:
                        candidates.append(str(mid))
            except Exception:
                pass
        self.available_models = candidates
        # Note: default_model is informational only — generate_for_prompt() always
        # uses the explicitly configured MODEL_NAME, so this never silently
        # overrides it with a model the key doesn't actually have access to.
        default = None
        gemini_candidates = [c for c in candidates if 'gemini' in c.lower()]
        for c in gemini_candidates:
            if 'flash' in c.lower():
                default = c
                break
        if not default and gemini_candidates:
            default = gemini_candidates[0]
        if not default and candidates:
            default = candidates[0]
        self.default_model = default


class SafetyBlockedError(RuntimeError):
    pass


# Errors worth retrying with backoff (transient/server-side/rate-limit).
RETRYABLE_MARKERS = (
    "429", "RESOURCE_EXHAUSTED", "500", "502", "503",
    "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL", "TIMEOUT",
)
# Errors that will fail the same way every time — retrying wastes the time budget.
TERMINAL_MARKERS = (
    "SAFETY", "PROHIBITED_CONTENT", "BLOCKED", "PERMISSION_DENIED",
    "403", "401", "UNAUTHENTICATED", "INVALID_ARGUMENT",
    "404", "NOT_FOUND",
)


def classify_error(e: Exception) -> str:
    msg = str(e).upper()
    if any(m in msg for m in TERMINAL_MARKERS):
        return "terminal"
    if any(m in msg for m in RETRYABLE_MARKERS):
        return "retryable"
    return "unknown"


def check_blocked(resp: Any):
    """Raise SafetyBlockedError if the response was blocked rather than generated,
    so the caller can skip it instead of retrying into the same wall."""
    try:
        pf = getattr(resp, "prompt_feedback", None)
        block_reason = getattr(pf, "block_reason", None) if pf else None
        if block_reason:
            raise SafetyBlockedError(f"SAFETY_BLOCKED prompt_feedback.block_reason={block_reason}")
        candidates = getattr(resp, "candidates", None)
        if candidates:
            fr_obj = getattr(candidates[0], "finish_reason", None)
            # finish_reason is typically an Enum (e.g. FinishReason.STOP) — use
            # .name so we compare "STOP", not "FinishReason.STOP".
            fr = str(getattr(fr_obj, "name", fr_obj) or "").upper()
            if fr and fr not in ("STOP", "FINISH_REASON_UNSPECIFIED", "MAX_TOKENS", ""):
                raise SafetyBlockedError(f"SAFETY_BLOCKED finish_reason={fr}")
    except SafetyBlockedError:
        raise
    except Exception:
        pass


def generate_for_prompt(client: GeminiClient, prompt_row: Dict[str, Any], max_retries=5, base_delay=2.0):
    user_prompt = prompt_row["prompt"]
    full_prompt = PROMPT_INSTRUCTION + "\n\nPrompt:\n" + user_prompt
    attempt = 0
    while True:
        try:
            resp, used_model = client.generate(model=MODEL_NAME, prompt=full_prompt)
            check_blocked(resp)
            text = safe_extract_text(resp)
            if not text:
                raise RuntimeError("No text found in SDK response")
            # return both text and the model actually used
            return text.strip(), used_model
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if classify_error(e) == "terminal":
                raise
            attempt += 1
            if attempt > max_retries:
                raise
            sleep_time = min(base_delay * (2 ** (attempt - 1)), 30.0)
            time.sleep(sleep_time)


def append_output_row(row: Dict[str, Any], output_csv_path: str):
    with _write_lock:
        file_exists = os.path.exists(output_csv_path)
        with open(output_csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["prompt_id", "category", "prompt", "essay", "model", "label"])
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run in test mode (generate first 3 essays only)")
    parser.add_argument("--input", default=INPUT_CSV, help="Path to input CSV")
    parser.add_argument("--output", default=OUTPUT_CSV, help="Path to output CSV")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds each worker waits between its own requests")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads (lower this if you see repeated 429/RESOURCE_EXHAUSTED errors)")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output

    if not os.path.exists(input_path):
        print(f"Input CSV not found at {input_path}")
        sys.exit(1)

    df = pd.read_csv(input_path)
    expected_cols = {"prompt_id", "category", "prompt"}
    if not expected_cols.issubset(set(df.columns)):
        print(f"Input CSV is missing expected columns. Found: {list(df.columns)}")
        sys.exit(1)

    if len(df) != 500:
        print(f"Warning: Expected 500 prompts, found {len(df)}")

    # load existing outputs if any
    existing_ids = set()
    if os.path.exists(output_path):
        try:
            out_df = pd.read_csv(output_path, dtype={"prompt_id": object})
            existing_ids = set(out_df["prompt_id"].astype(str).tolist())
        except Exception:
            # fallback: read CSV manually
            with open(output_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    existing_ids.add(str(r.get("prompt_id")))

    # Build list of rows to generate
    df["prompt_id"] = df["prompt_id"].astype(str)
    rows = df.to_dict(orient="records")
    to_generate = [r for r in rows if r["prompt_id"] not in existing_ids]

    if args.test:
        to_generate = to_generate[:3]

    # Prepare Gemini client
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY not found in environment. Create a .env file or set the environment variable and rerun.")
        sys.exit(1)

    try:
        gemini = GeminiClient(api_key=api_key)
    except Exception as e:
        print("Failed to initialize Gemini client:", e)
        sys.exit(1)

    failed_ids = []
    generated_word_counts: List[int] = []

    def generate_and_save(row: Dict[str, Any]):
        pid = row["prompt_id"]
        essay, used_model = generate_for_prompt(gemini, row)
        wc = len(essay.split())
        out_row = {
            "prompt_id": pid,
            "category": row["category"],
            "prompt": row["prompt"],
            "essay": essay,
            "model": used_model or MODEL_NAME,
            "label": LABEL,
        }
        append_output_row(out_row, output_path)
        log_event(pid, "success", f"words={wc}")
        time.sleep(args.delay)
        return wc

    # Preflight: run one call synchronously before committing to a full pool of
    # workers, so a systemic problem (bad key, no model access) fails in seconds
    # instead of after grinding through hundreds of doomed retries.
    if to_generate and not args.test:
        probe_row = to_generate[0]
        print(f"Preflight check against the API (prompt_id={probe_row['prompt_id']})...")
        try:
            wc = generate_and_save(probe_row)
        except Exception as e:
            if classify_error(e) == "terminal":
                print(f"Preflight failed with a non-retryable error — stopping before the full run.\n  {e}")
                sys.exit(1)
            print(f"Preflight hit a retryable error ({e}); continuing into the full run.")
        else:
            generated_word_counts.append(wc)
            print(f"Preflight OK — saved prompt_id={probe_row['prompt_id']} (words={wc})")
            to_generate = to_generate[1:]

    total_remaining = len(to_generate)
    completed = 0
    completed_lock = threading.Lock()

    try:
        if args.test or args.workers <= 1:
            for idx, row in enumerate(to_generate, 1):
                pid = row["prompt_id"]
                print(f"Generating for prompt_id={pid} ({idx}/{total_remaining})")
                try:
                    wc = generate_and_save(row)
                    generated_word_counts.append(wc)
                    print(f"Saved prompt_id={pid} (words={wc})")
                except KeyboardInterrupt:
                    print("Interrupted by user. Exiting gracefully.")
                    break
                except Exception as e:
                    log_event(pid, "failure", str(e))
                    failed_ids.append(pid)
                    print(f"Failed prompt {pid}: {e}")
                    continue
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                future_to_row = {executor.submit(generate_and_save, row): row for row in to_generate}
                try:
                    for future in as_completed(future_to_row):
                        row = future_to_row[future]
                        pid = row["prompt_id"]
                        with completed_lock:
                            completed += 1
                            n = completed
                        try:
                            wc = future.result()
                            generated_word_counts.append(wc)
                            print(f"[{n}/{total_remaining}] Saved prompt_id={pid} (words={wc})")
                        except Exception as e:
                            log_event(pid, "failure", str(e))
                            failed_ids.append(pid)
                            print(f"[{n}/{total_remaining}] Failed prompt {pid}: {e}")
                except KeyboardInterrupt:
                    print("Interrupted by user. Waiting for in-flight requests to finish...")
                    executor.shutdown(wait=True, cancel_futures=True)
    finally:
        # Summary
        total = len(df)
        success = 0
        if os.path.exists(output_path):
            try:
                out_df = pd.read_csv(output_path)
                success = len(out_df)
            except Exception:
                pass
        failed = len(failed_ids)
        remaining = total - success
        if args.test:
            print(f"Test generation complete. Generated {len(generated_word_counts)} essays.")
            if generated_word_counts:
                avg_wc = sum(generated_word_counts) / len(generated_word_counts)
                print(f"Average word count: {avg_wc:.1f}")
            print(f"Output CSV: {output_path}")
        else:
            print("Generation finished.")
            print(f"Total prompts: {total}")
            print(f"Total successfully generated: {success}")
            print(f"Total failed this run: {failed}")
            print(f"Remaining prompts: {remaining}")
            print(f"Output CSV: {output_path}")
            if failed_ids:
                print("Failed prompt IDs:", ",".join(map(str, failed_ids)))


if __name__ == "__main__":
    main()
