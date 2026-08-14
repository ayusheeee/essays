#!/usr/bin/env python3
import argparse
import csv
import os
import sys
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

INPUT_CSV = os.path.join(os.path.dirname(__file__), "500_admissions_prompts.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "ai_admissions_essays.csv")
LOG_FILE = os.path.join(os.path.dirname(__file__), "generation_log.txt")
MODEL_NAME = "gemini-2.5-flash-lite"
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


def log_event(prompt_id: Any, status: str, message: str = ""):
    ts = datetime.utcnow().isoformat() + "Z"
    line = f"{ts}\t{prompt_id}\t{status}\t{message}\n"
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
        # Try a few import styles for the official Google GenAI SDK
        errors = []
        try:
            import google_genai as gg

            # Try client constructor
            try:
                self.client = gg.Client(api_key=self.api_key)
                self._caller = self._call_google_genai_client
                try:
                    self._discover_models()
                except Exception:
                    pass
                return
            except Exception:
                pass
            # Try top-level generate
            try:
                gg.configure(api_key=self.api_key)
                self.client = gg
                self._caller = self._call_generic_generate
                try:
                    self._discover_models()
                except Exception:
                    pass
                return
            except Exception:
                pass
        except Exception as e:
            errors.append(str(e))

        try:
            from google import genai as ggenai

            try:
                ggenai.configure(api_key=self.api_key)
                self.client = ggenai
                self._caller = self._call_generic_generate
                try:
                    self._discover_models()
                except Exception:
                    pass
                return
            except Exception:
                pass
            # Some installs expose a Client class under google.genai
            try:
                if hasattr(ggenai, "Client"):
                    self.client = ggenai.Client(api_key=self.api_key)
                    self._caller = self._call_google_genai_client
                    try:
                        self._discover_models()
                    except Exception:
                        pass
                    return
            except Exception:
                pass
        except Exception as e:
            errors.append(str(e))

        try:
            import google.generativeai as gga

            try:
                gga.configure(api_key=self.api_key)
                self.client = gga
                self._caller = self._call_generic_generate
                try:
                    self._discover_models()
                except Exception:
                    pass
                return
            except Exception:
                pass
        except Exception as e:
            errors.append(str(e))

        raise RuntimeError("Could not initialize google-genai SDK. Install 'google-genai' and ensure it's importable. Debug: " + "; ".join(errors))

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
                # attempt to iterate all discovered candidate models and try them
                tried = []
                candidates = getattr(self, "available_models", []) or []
                for alt in candidates:
                    if not alt or alt == model:
                        continue
                    tried.append(alt)
                    try:
                        resp, used_model = self._caller(model=alt, prompt=prompt, **kwargs)
                        return resp, used_model
                    except Exception as e2:
                        # if still NOT_FOUND continue to next candidate
                        continue
                # nothing worked
                raise RuntimeError(
                    f"No accessible Gemini model found for this API key. Tried model '{model}' and candidates: {candidates}. Last error: {msg}"
                )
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
        # expose discovered models
        # Allow an explicit preferred model via env var, otherwise prefer known-working flash models
        default = None
        pref = os.getenv("PREFERRED_MODEL")
        if pref:
            # prefer exact match first, then substring match
            for c in candidates:
                if c == pref:
                    default = c
                    break
            if not default:
                for c in candidates:
                    if pref.lower() in c.lower():
                        default = c
                        break

        if not default:
            # Common preferred names (try full identifiers and short forms)
            preferred_names = [
                "models/gemini-flash-latest",
                "gemini-flash-latest",
                "models/gemini-2.5-flash",
                "gemini-2.5-flash",
                "models/gemini-2.5-flash-lite",
                "gemini-2.5-flash-lite",
            ]
            for name in preferred_names:
                for c in candidates:
                    if name in str(c).lower():
                        default = c
                        break
                if default:
                    break

        # Fallback: prefer any non-lite gemini, otherwise first candidate
        if not default:
            gemini_candidates = [c for c in candidates if 'gemini' in str(c).lower()]
            for c in gemini_candidates:
                if 'lite' not in str(c).lower():
                    default = c
                    break
        if not default and candidates:
            default = candidates[0]

        self.default_model = default


def generate_for_prompt(client: GeminiClient, prompt_row: Dict[str, Any], max_retries=10, base_delay=2.0):
    """Generate an essay for a single prompt with quota-aware retries.

    - Honors explicit RetryInfo-like delays reported in error messages (e.g. '51s').
    - Uses exponential backoff when no explicit retry delay is present.
    - Retries on transient errors and RESOURCE_EXHAUSTED (429) until max_retries.
    """
    import re

    prompt_id = prompt_row["prompt_id"]
    user_prompt = prompt_row["prompt"]
    full_prompt = PROMPT_INSTRUCTION + "\n\nPrompt:\n" + user_prompt
    attempt = 0
    while attempt <= max_retries:
        try:
            model_to_use = getattr(client, "default_model", None) or MODEL_NAME
            resp, used_model = client.generate(model=model_to_use, prompt=full_prompt)
            text = safe_extract_text(resp)
            if not text:
                raise RuntimeError("No text found in SDK response")
            return text.strip(), used_model
        except KeyboardInterrupt:
            raise
        except Exception as e:
            attempt += 1
            msg = str(e)
            # Try to extract an explicit retry delay from the error text, e.g. 'retry in 51.38s' or 'retryDelay': '51s'
            retry_seconds = None
            # Look for patterns like 'retry in 51.381601443s' or 'retryDelay': '51s'
            m = re.search(r"retry[^0-9\n\r]{0,10}([0-9]+(?:\.[0-9]+)?)s", msg, flags=re.IGNORECASE)
            if not m:
                m = re.search(r"retryDelay[^0-9\n\r]{0,20}([0-9]+(?:\.[0-9]+)?)s", msg, flags=re.IGNORECASE)
            if m:
                try:
                    retry_seconds = float(m.group(1))
                except Exception:
                    retry_seconds = None

            if retry_seconds is not None:
                sleep_time = max(retry_seconds, base_delay)
                log_event(prompt_id, "retry", f"attempt={attempt} retry_delay={sleep_time}s err={msg}")
                time.sleep(sleep_time)
            else:
                # Fallback exponential backoff
                if attempt > max_retries:
                    # re-raise the last exception after exhausting attempts
                    raise
                sleep_time = base_delay * (2 ** (attempt - 1))
                log_event(prompt_id, "retry", f"attempt={attempt} backoff={sleep_time}s err={msg}")
                time.sleep(sleep_time)


def append_output_row(row: Dict[str, Any], output_csv_path: str):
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
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between requests")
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
    try:
        for idx, row in enumerate(to_generate, 1):
            pid = row["prompt_id"]
            cat = row["category"]
            prompt_text = row["prompt"]
            print(f"Generating for prompt_id={pid} ({idx}/{len(to_generate)})")
            try:
                essay, used_model = generate_for_prompt(gemini, row)
                # Simple word count
                wc = len(essay.split())
                generated_word_counts.append(wc)
                out_row = {
                    "prompt_id": pid,
                    "category": cat,
                    "prompt": prompt_text,
                    "essay": essay,
                    "model": used_model or MODEL_NAME,
                    "label": LABEL,
                }
                append_output_row(out_row, output_path)
                log_event(pid, "success", f"words={wc}")
                print(f"Saved prompt_id={pid} (words={wc})")
                time.sleep(args.delay)
            except KeyboardInterrupt:
                print("Interrupted by user. Exiting gracefully.")
                break
            except Exception as e:
                tb = traceback.format_exc()
                log_event(pid, "failure", str(e))
                failed_ids.append(pid)
                print(f"Failed prompt {pid}: {e}")
                # continue to next
                continue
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
