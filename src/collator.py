"""Tutorial data collator for Audio Flamingo 3 audio captioning."""

from __future__ import annotations

from typing import Any

from .data import audio_to_mono_numpy


class AudioFlamingo3DataCollator:
    """Build tutorial or assistant-only batches from the AF3 chat template.

    The pinned processor masks audio and padding tokens. The tutorial also
    supervises prompt text. Assistant-only mode additionally masks the exact
    generation prompt, including the assistant header.
    """

    def __init__(
        self,
        processor: Any,
        instruction: str = "Describe the audio.",
        *,
        assistant_only: bool = False,
    ) -> None:
        self.processor = processor
        self.instruction = instruction
        self.assistant_only = assistant_only

    def __call__(self, features: list[dict[str, Any]]) -> Any:
        conversations = []

        for feature in features:
            sample = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.instruction},
                        {"type": "audio", "audio": audio_to_mono_numpy(feature["audio"])},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": feature["caption"]}],
                },
            ]
            conversations.append(sample)

        batch = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            output_labels=True,
        )
        if not self.assistant_only:
            return batch

        prompts = self.processor.apply_chat_template(
            [conversation[:1] for conversation in conversations],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        labels = batch["labels"].clone()
        for index, row in enumerate(labels):
            prompt_ids = prompts["input_ids"][index][prompts["attention_mask"][index].bool()]
            text_positions = batch["attention_mask"][index].nonzero(as_tuple=True)[0]
            prompt_positions = text_positions[:prompt_ids.numel()]
            if not batch["input_ids"][index][prompt_positions].equal(prompt_ids):
                raise ValueError(f"Generation prompt does not match training token prefix for row {index}")
            row[prompt_positions] = -100
            if not (row != -100).any():
                raise ValueError(f"No assistant tokens available for training in row {index}")
        batch["labels"] = labels
        return batch
