from __future__ import annotations

import random
from datetime import datetime
from pathlib import Path

from scripts.chat_llm import call_llm
from src.model_routing import ModelRouter, ModuleType

SUMMARY_MIN_TURNS = 15
SUMMARY_MAX_TURNS = 20

SUMMARY_RULES_PROMPT = (
    "你是会话摘要器。严格遵循以下规则输出摘要，不要输出额外解释。\n"
    "规则：\n"
    "1) 不要无限堆积对话。\n"
    "2) 每完成一段子任务，自动精简总结。\n"
    "3) 只保留：已完成、待完成、关键配置、用户硬性要求。\n"
    "4) 新段落只继承摘要，抛弃全部过程流水账。\n"
    "5) 用中文输出，简洁清晰，可直接作为下一段会话的上下文。\n"
    "输出格式必须为：\n"
    "## 已完成\n- ...\n"
    "## 待完成\n- ...\n"
    "## 关键配置\n- ...\n"
    "## 用户硬性要求\n- ...\n"
)


class ConversationMemoryRelay:
    def __init__(self, root: Path, min_turns: int = SUMMARY_MIN_TURNS, max_turns: int = SUMMARY_MAX_TURNS) -> None:
        self.root = root
        self.summary_file = self.root / "memory" / "relay_summary.md"
        self.summary_history_file = self.root / "memory" / "relay_summary_history.md"
        self.summary_counter_file = self.root / "memory" / "relay_summary_counter.txt"

        self.min_turns = min_turns
        self.max_turns = max_turns
        self.turn_count = 0
        self.segment_id = 1
        self.segment_messages: list[dict[str, str]] = []
        self.summary_version = 0
        self.last_summary_at = ""
        self.global_summary_version = self._load_global_counter()
        self.relay_summary = self._load_summary()
        self.next_summary_turn = self._next_summary_turn()

    def _next_summary_turn(self) -> int:
        return random.randint(self.min_turns, self.max_turns)

    def _load_summary(self) -> str:
        if not self.summary_file.exists():
            return ""
        raw = self.summary_file.read_text(encoding="utf-8").strip()
        if "\n---\n" not in raw:
            return raw
        header, body = raw.split("\n---\n", 1)
        for line in header.splitlines():
            if line.startswith("version:"):
                value = line.split(":", 1)[1].strip()
                if value.isdigit():
                    self.summary_version = int(value)
            if line.startswith("updated_at:"):
                self.last_summary_at = line.split(":", 1)[1].strip()
        return body.strip()

    def _timestamp(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _load_global_counter(self) -> int:
        if not self.summary_counter_file.exists():
            return 0
        raw = self.summary_counter_file.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else 0

    def _save_global_counter(self) -> None:
        self.summary_counter_file.parent.mkdir(parents=True, exist_ok=True)
        self.summary_counter_file.write_text(str(self.global_summary_version), encoding="utf-8")

    def save_summary(self, trigger: str, source_segment_id: int) -> None:
        self.summary_file.parent.mkdir(parents=True, exist_ok=True)
        self.global_summary_version += 1
        self.summary_version = self.global_summary_version
        self.last_summary_at = self._timestamp()
        self._save_global_counter()
        content = (
            "# relay-summary\n"
            f"version: {self.summary_version}\n"
            f"updated_at: {self.last_summary_at}\n"
            f"source_segment_id: {source_segment_id}\n"
            f"trigger: {trigger}\n"
            "---\n"
            f"{self.relay_summary.strip()}\n"
        )
        self.summary_file.write_text(content, encoding="utf-8")

    def append_history(self, trigger: str, source_segment_id: int) -> None:
        self.summary_history_file.parent.mkdir(parents=True, exist_ok=True)
        history_block = (
            f"\n## v{self.summary_version} | {self.last_summary_at} | segment {source_segment_id} | {trigger}\n"
            f"{self.relay_summary.strip()}\n"
        )
        with self.summary_history_file.open("a", encoding="utf-8") as f:
            f.write(history_block)

        daily_file = self.root / "memory" / f"{datetime.now().strftime('%Y-%m-%d')}.md"
        daily_block = (
            f"\n## RelaySummary v{self.summary_version} | {self.last_summary_at}\n"
            f"- segment: {source_segment_id}\n"
            f"- trigger: {trigger}\n"
            f"{self.relay_summary.strip()}\n"
        )
        with daily_file.open("a", encoding="utf-8") as f:
            f.write(daily_block)

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        self.segment_messages.append({"role": "user", "content": user_text})
        self.segment_messages.append({"role": "assistant", "content": assistant_text})
        self.turn_count += 1

    def should_summarize(self) -> bool:
        return self.turn_count >= self.next_summary_turn

    def begin_new_segment(self, keep_summary: bool = True) -> None:
        if not keep_summary:
            self.relay_summary = ""
            self.last_summary_at = ""
            if self.summary_file.exists():
                self.summary_file.unlink()
        self.segment_messages = []
        self.turn_count = 0
        self.segment_id += 1
        self.next_summary_turn = self._next_summary_turn()

    def relay_system_message(self) -> str:
        if not self.relay_summary:
            return ""
        return (
            "这是上一段会话的摘要接力，只能基于该摘要继承上下文，不要引用旧流水账：\n"
            f"{self.relay_summary}"
        )


def summarize_and_rollover(
    router: ModelRouter,
    memory: ConversationMemoryRelay,
    timeout_seconds: int,
    trigger: str,
) -> str:
    if not memory.segment_messages:
        memory.begin_new_segment(keep_summary=True)
        return "No turns to summarize; started a new segment."

    transcript_lines = []
    for msg in memory.segment_messages:
        role = "用户" if msg["role"] == "user" else "助手"
        transcript_lines.append(f"[{role}] {msg['content']}")
    transcript = "\n".join(transcript_lines)

    user_prompt = (
        f"触发原因: {trigger}\n"
        f"上一段摘要（若为空则无）:\n{memory.relay_summary or '(无)'}\n\n"
        "本段完整对话流水:\n"
        f"{transcript}"
    )
    summary = call_llm(
        router,
        ModuleType.REASONING,
        [
            {"role": "system", "content": SUMMARY_RULES_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        timeout_seconds=timeout_seconds,
        override_temperature=0.2,
    ).strip()

    memory.relay_summary = summary
    source_segment_id = memory.segment_id
    memory.save_summary(trigger=trigger, source_segment_id=source_segment_id)
    memory.append_history(trigger=trigger, source_segment_id=source_segment_id)
    memory.begin_new_segment(keep_summary=True)
    return "Segment summarized and rolled over."
