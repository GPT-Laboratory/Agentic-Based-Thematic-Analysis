"""Deterministic offline stand-in for an LLM, used to test the pipeline wiring
without spending API credits. It reads each prompt and returns valid JSON."""
from __future__ import annotations

import json
import re
from typing import Any

from crewai.llms.base_llm import BaseLLM


def _text(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    return "\n".join(str(m.get("content", "")) for m in messages)


class FakeLLM(BaseLLM):
    model: str = "fake/offline"

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        p = _text(messages)
        if "Identify the key point of data segment" in p:
            seg = re.search(r"ORIGINAL SEGMENT START ----\s*(.*?)\s*---- ORIGINAL SEGMENT END", p, re.S)
            words = (seg.group(1) if seg else "text").split()
            kp = " ".join(words[:9])
            if "so much" in kp:       # simulate a model that rewords the passage slightly
                kp = kp.replace("so much", "very much")
            data = {"key_points": [{"key_point": kp, "description": "Fake key point."}]}
        elif "Perform open coding" in p:
            seg = re.search(r"ORIGINAL SEGMENT START ----\s*(.*?)\s*---- ORIGINAL SEGMENT END", p, re.S)
            words = (seg.group(1) if seg else "text").split()
            data = {"codes": [{"code": "Code about " + " ".join(words[:3]).lower(),
                               "description": "Fake description.",
                               "supporting_quote": " ".join(words[:8]),
                               "code_type": "semantic"}]}
        elif "into sub-categories, based on their" in p:
            block = p.split("---- ITEMS START ----")[1].split("---- ITEMS END ----")[0]
            ids = re.findall(r"(C\d{4}-\d+)", block)
            half = max(1, len(ids) // 2)
            data = {"subcategories": [
                {"name": "Sub A", "definition": "First half.", "code_ids": ids[:half] + ["C9999-9"]},
                {"name": "Sub B", "definition": "Second half.", "code_ids": ids[half:-1]}],
                "unassigned_code_ids": []}
            if "(reassignment)" in p:
                data = {"subcategories": [{"name": "Sub B", "definition": "x", "code_ids": ids}],
                        "unassigned_code_ids": []}
        elif "group the sub-categories" in p:
            block = p.split("---- SUB-CATEGORIES START ----")[1].split("---- SUB-CATEGORIES END ----")[0]
            ids = list(dict.fromkeys(re.findall(r"(SC\d{3})", block)))
            data = {"categories": [{"name": "Theme 1", "definition": "All.", "subcategory_ids": ids,
                                    "narrative": "Fake narrative."}],
                    "unassigned_subcategory_ids": []}
        elif "faithful summary" in p:
            data = {"summary": "A fake summary.", "key_points": ["point one"]}
        else:
            # converter / repair prompts: echo the first JSON object found
            m = re.search(r"\{.*\}", p, re.S)
            return m.group(0) if m else "{}"
        out = json.dumps(data)
        if response_model is not None:
            return response_model.model_validate_json(out)
        return out
