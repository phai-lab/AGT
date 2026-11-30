from __future__ import annotations

import json
import os
from pathlib import Path
import time

from PIL import Image

from ..verify import validate_verdicts

DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B"

RETRY_FEEDBACK = ("\n\nYour previous response failed validation; re-check the attachments and correct this without changing the task identity.\n"
                  "Validation error: {error}\n")


def task_prompt(prompt: str, schema: dict, candidates: dict) -> str:
    identity = {"template_id": candidates["template_id"], "page_index": candidates["page_index"],
                "candidate_ids": [c["candidate_id"] for c in candidates["candidates"]]}
    return (prompt + "\n\nTask identity (return template_id and page_index verbatim; answer every listed candidate_id exactly once):\n"
            + json.dumps(identity) + "\n"
            + "\nReturn exactly one JSON object that conforms to this JSON Schema:\n" + json.dumps(schema) + "\n")


class QwenVerifier:
    def __init__(self, model_id_or_path: str = DEFAULT_MODEL, device: str = "cuda", dtype: str = "bfloat16", *,
                 revision: str | None = None, max_model_len: int = 65536, max_new_tokens: int = 16384,
                 gpu_memory_utilization: float = 0.85, enable_thinking: bool = False, temperature: float = 0.0, seed: int = 0):
        if device.startswith("cuda:"):
            os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        self._sampling, self._structured = SamplingParams, StructuredOutputsParams
        self.model = model_id_or_path
        self.enable_thinking, self.temperature, self.max_new_tokens, self.seed = enable_thinking, temperature, max_new_tokens, seed
        self.llm = LLM(model=model_id_or_path, revision=revision, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, seed=seed, tensor_parallel_size=1,
                       limit_mm_per_prompt={"image": 32, "video": 0},
                       structured_outputs_config={"backend": "xgrammar", "reasoning_parser": "qwen3" if enable_thinking else ""})

    def generate(self, images: list, prompt: str, schema: dict) -> tuple[dict, str]:
        content = [{"type": "image_pil", "image_pil": im if isinstance(im, Image.Image) else Image.open(im).convert("RGB")} for im in images]
        content.append({"type": "text", "text": prompt})
        params = self._sampling(temperature=self.temperature, max_tokens=self.max_new_tokens, seed=self.seed,
                                structured_outputs=self._structured(json=schema))
        out = self.llm.chat([{"role": "user", "content": content}], params, use_tqdm=False,
                            chat_template_kwargs={"enable_thinking": self.enable_thinking})[0].outputs[0]
        text = out.text.split("</think>")[-1].strip()
        return json.loads(text), out.text

    def send_page(self, page_dir: Path, prompt: str, schema: dict, maximum_retries: int = 2) -> dict:
        page_dir = Path(page_dir)
        if (page_dir / "verdicts.json").exists():
            return {"status": "ready", "reused": True, **json.loads((page_dir / "verdicts.json").read_text())}
        candidates = json.loads((page_dir / "candidates.json").read_text())
        expected = [c["candidate_id"] for c in candidates["candidates"]]
        images = [page_dir / "source.png", *sorted(page_dir.glob("candidates_*.png"))]
        base = task_prompt(prompt, schema, candidates)
        attempts = page_dir / "attempts"
        attempts.mkdir(exist_ok=True)
        next_id = max([int(p.name) for p in attempts.iterdir() if p.is_dir() and p.name.isdigit()], default=0) + 1
        feedback, errors = "", []
        for offset in range(maximum_retries + 1):
            attempt_id = f"{next_id + offset:04d}"
            attempt = attempts / attempt_id
            attempt.mkdir()
            (attempt / "prompt.md").write_text(base + feedback, encoding="utf-8")
            started = time.time()
            try:
                answer, raw = self.generate(images, base + feedback, schema)
            except ValueError as exc:
                answer, raw = None, str(exc)
            seconds = round(time.time() - started, 1)
            (attempt / "response.txt").write_text(raw, encoding="utf-8")
            try:
                if answer is None:
                    raise ValueError("response is not valid JSON: " + raw[:200])
                validate_verdicts(answer, schema, candidates["template_id"], candidates["page_index"], expected)
            except ValueError as exc:
                errors.append(f"attempt {attempt_id}: {exc}")
                feedback = RETRY_FEEDBACK.format(error=exc)
                continue
            (attempt / "response.json").write_text(json.dumps(answer, indent=2) + "\n")
            record = {"status": "ready", "template_id": candidates["template_id"], "page_index": candidates["page_index"],
                      "attempt_id": attempt_id, "model": self.model, "enable_thinking": self.enable_thinking,
                      "seconds": seconds, "images": [p.name for p in images], "verdicts": answer["verdicts"]}
            (page_dir / "verdicts.json").write_text(json.dumps(record, indent=2) + "\n")
            return record
        return {"status": "failed", "errors": errors}
