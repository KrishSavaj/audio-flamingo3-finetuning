"""Unit and integration tests for the tutorial preprocessing pipeline.

Run default (offline) tests:
    python -m unittest discover -s tests -v

Optional integration tests (download audio / processor, not run in Checkpoint A):
    RUN_DATASET_TESTS=1 python -m unittest discover -s tests -v
    RUN_PROCESSOR_TESTS=1 python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.collator import AudioFlamingo3DataCollator  # noqa: E402
from src.config import load_config  # noqa: E402


class StubProcessor:
    def __init__(self) -> None:
        self.calls = []

    def apply_chat_template(self, conversations, **kwargs):
        self.calls.append((conversations, kwargs))
        return {"input_ids": torch.zeros((len(conversations), 1), dtype=torch.long)}


class FakeSamples:
    def __init__(self, num_samples: int = 16000) -> None:
        self.data = torch.zeros((2, num_samples), dtype=torch.float32)
        self.sample_rate = 16000


class FakeAudio:
    def __init__(self, num_samples: int = 16000) -> None:
        self.num_samples = num_samples

    def get_all_samples(self) -> FakeSamples:
        return FakeSamples(self.num_samples)


class TestTutorialConfig(unittest.TestCase):
    def test_config_matches_tutorial(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg["dataset"]["id"], "OpenSound/AudioCaps")
        self.assertEqual(cfg["dataset"]["revision"], "b29b3243d6ce49c2cd0d48d4b5f0701ae7969ded")
        self.assertEqual(cfg["dataset"]["train_examples"], 1000)
        self.assertEqual(cfg["dataset"]["eval_examples"], 100)
        self.assertEqual(cfg["dataset"]["sampling_rate"], 16000)
        self.assertEqual(cfg["model"]["id"], "nvidia/audio-flamingo-3-hf")
        self.assertEqual(cfg["model"]["revision"], "7d4bae64ee29878af6504ae6f6bb3e40492838ad")
        self.assertEqual(
            cfg["training"],
            {
                "per_device_train_batch_size": 4,
                "per_device_eval_batch_size": 4,
                "gradient_accumulation_steps": 4,
                "learning_rate": 1.0e-4,
                "max_steps": 500,
                "bf16": True,
                "logging_steps": 10,
                "eval_steps": 100,
                "save_steps": 250,
                "save_total_limit": 2,
                "save_only_model": True,
                "eval_strategy": "steps",
                "save_strategy": "steps",
                "remove_unused_columns": False,
                "dataloader_num_workers": 0,
                "gradient_checkpointing": True,
                "report_to": "none",
            },
        )
        self.assertEqual(
            cfg["lora"],
            {
                "r": 16,
                "lora_alpha": 32,
                "target_modules": [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                "lora_dropout": 0.05,
                "bias": "none",
                "task_type": "CAUSAL_LM",
            },
        )


class TestCollator(unittest.TestCase):
    def test_conversation_and_label_flags(self) -> None:
        processor = StubProcessor()
        collator = AudioFlamingo3DataCollator(processor, "Describe the audio.")
        result = collator([{"audio": FakeAudio(), "caption": "A dog barks."}])

        self.assertIn("input_ids", result)
        conversations, kwargs = processor.calls[0]
        self.assertTrue(kwargs["output_labels"])
        self.assertFalse(kwargs["add_generation_prompt"])
        self.assertTrue(kwargs["return_dict"])
        self.assertEqual(kwargs["tokenize"], True)

        conversation = conversations[0]
        self.assertEqual(conversation[0]["role"], "user")
        self.assertEqual(conversation[0]["content"][0], {"type": "text", "text": "Describe the audio."})
        audio = conversation[0]["content"][1]["audio"]
        self.assertIsInstance(audio, np.ndarray)
        self.assertEqual(audio.shape, (16000,))
        self.assertEqual(conversation[1]["role"], "assistant")
        self.assertEqual(conversation[1]["content"][0]["text"], "A dog barks.")


@unittest.skipUnless(os.environ.get("RUN_DATASET_TESTS") == "1", "network/audio integration test disabled")
class TestStreamingDataset(unittest.TestCase):
    def test_first_example_and_16khz(self) -> None:
        from src.data import audio_to_mono_numpy, build_streaming_datasets

        cfg = load_config()
        train_dataset, _ = build_streaming_datasets(cfg)
        sample = next(iter(train_dataset))
        self.assertEqual(int(sample["audiocap_id"]), 91139)
        self.assertEqual(sample["caption"], "A woman talks nearby as water pours")
        samples = sample["audio"].get_all_samples()
        self.assertEqual(int(samples.sample_rate), 16000)
        waveform = audio_to_mono_numpy(sample["audio"])
        self.assertEqual(waveform.shape, (160000,))
        self.assertTrue(np.isfinite(waveform).all())


@unittest.skipUnless(os.environ.get("RUN_PROCESSOR_TESTS") == "1", "processor integration test disabled")
class TestProcessorIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from src.data import build_streaming_datasets
        from src.model import load_processor

        cls.cfg = load_config()
        cls.processor = load_processor(cls.cfg)
        train_dataset, _ = build_streaming_datasets(cls.cfg)
        cls.features = []
        cls.meta = []
        for index, sample in enumerate(train_dataset):
            if index >= 4:
                break
            samples = sample["audio"].get_all_samples()
            cls.meta.append(
                {
                    "audiocap_id": int(sample["audiocap_id"]),
                    "caption": sample["caption"],
                    "sample_rate": int(samples.sample_rate),
                }
            )
            cls.features.append({"audio": sample["audio"], "caption": sample["caption"]})
        cls.collator = AudioFlamingo3DataCollator(cls.processor, cls.cfg["dataset"]["instruction"])

    def test_processor_chat_template(self) -> None:
        from src.data import audio_to_mono_numpy

        audio_array = audio_to_mono_numpy(self.features[0]["audio"])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the audio."},
                    {"type": "audio", "audio": audio_array},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.assertIn("Describe the audio.", text)
        self.assertIn("<sound>", text)
        self.assertIn("assistant", text)

    def _label_alignment(self):
        from src.data import audio_to_mono_numpy

        audio_array = audio_to_mono_numpy(self.features[0]["audio"])
        user_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the audio."},
                {"type": "audio", "audio": audio_array},
            ],
        }
        assistant_message = {
            "role": "assistant",
            "content": [{"type": "text", "text": self.features[0]["caption"]}],
        }
        prompt = self.processor.apply_chat_template(
            [user_message],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        labelled = self.processor.apply_chat_template(
            [[user_message, assistant_message]],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            output_labels=True,
        )
        prompt_ids = prompt["input_ids"][0]
        full_ids = labelled["input_ids"][0]
        labels = labelled["labels"][0]
        prompt_len = prompt_ids.shape[0]
        self.assertTrue(torch.equal(prompt_ids, full_ids[:prompt_len]))
        return full_ids, labels, prompt_len

    def test_tutorial_label_behavior(self) -> None:
        """The pinned tutorial processor supervises prompt/header and caption text.

        This is the observed behavior of AudioFlamingo3Processor in the pinned
        transformers version, and the supervisor approved preserving it.
        """
        full_ids, labels, prompt_len = self._label_alignment()
        prompt_supervised = labels[:prompt_len] != -100
        prompt_text = self.processor.tokenizer.decode(
            full_ids[:prompt_len][prompt_supervised], skip_special_tokens=True
        )
        assistant_supervised = labels[prompt_len:] != -100
        assistant_text = self.processor.tokenizer.decode(
            full_ids[prompt_len:][assistant_supervised], skip_special_tokens=True
        ).strip()

        self.assertEqual(int(prompt_supervised.sum()), 23)
        self.assertEqual(int(assistant_supervised.sum()), 9)
        self.assertIn("system", prompt_text)
        self.assertIn("Describe the audio.", prompt_text)
        self.assertIn("assistant", prompt_text)
        self.assertIn(self.features[0]["caption"].strip(), assistant_text)

    def test_one_and_batch_of_four(self) -> None:
        one = self.collator([self.features[0]])
        four = self.collator(self.features)

        for batch, expected_rows in ((one, 1), (four, 4)):
            self.assertEqual(batch["input_ids"].shape[0], expected_rows)
            for key in ("input_ids", "attention_mask", "labels"):
                self.assertIn(key, batch)
            self.assertEqual(tuple(batch["labels"].shape), tuple(batch["input_ids"].shape))
            self.assertEqual(tuple(batch["attention_mask"].shape), tuple(batch["input_ids"].shape))
            self.assertEqual(batch["input_ids"].dtype, torch.long)
            self.assertEqual(batch["labels"].dtype, torch.long)
            self.assertTrue((batch["labels"] == -100).any(), "audio/padding positions should be masked")
            self.assertTrue((batch["labels"] != -100).any(), "text tokens are supervised under tutorial behavior")
            self.assertGreater(len(batch.keys()), 3, "audio feature tensors should be present")

            for key, value in batch.items():
                if key not in ("input_ids", "attention_mask", "labels") and torch.is_tensor(value):
                    if value.is_floating_point():
                        self.assertTrue(torch.isfinite(value).all(), f"{key} contains non-finite values")

        for index, meta in enumerate(self.meta):
            self.assertEqual(meta["sample_rate"], 16000)
            labels = four["labels"][index]
            input_ids = four["input_ids"][index]
            supervised_text = self.processor.tokenizer.decode(
                input_ids[labels != -100], skip_special_tokens=True
            ).strip()
            self.assertIn(meta["caption"].strip(), supervised_text)

        attention_mask = four["attention_mask"]
        if (attention_mask == 0).any():
            self.assertTrue(torch.all(four["labels"][attention_mask == 0] == -100))


@unittest.skipUnless(os.environ.get("RUN_PROCESSOR_TESTS") == "1", "processor integration test disabled")
class TestAssistantOnlyProcessor(unittest.TestCase):
    def test_masks_prefix_and_padding_for_different_audio_lengths(self) -> None:
        from src.model import load_processor

        processor = load_processor(load_config())
        features = [
            {"audio": FakeAudio(16000), "caption": "A dog barks."},
            {"audio": FakeAudio(96000), "caption": "Water pours into a glass."},
        ]
        tutorial = AudioFlamingo3DataCollator(processor)(features)
        batch = AudioFlamingo3DataCollator(processor, assistant_only=True)(features)
        self.assertEqual(set(batch), set(tutorial))
        for key in batch.keys() - {"labels"}:
            self.assertTrue(torch.equal(batch[key], tutorial[key]), key)

        for index, feature in enumerate(features):
            unpadded = batch["attention_mask"][index].bool()
            labels = batch["labels"][index][unpadded]
            input_ids = batch["input_ids"][index][unpadded]
            # Confirm the caption and its terminator remain supervised, in order.
            supervised = labels[labels != -100]
            caption_ids = processor.tokenizer(feature["caption"], add_special_tokens=False)["input_ids"]
            self.assertEqual(supervised[:len(caption_ids)].tolist(), caption_ids)
            self.assertIn(processor.tokenizer.eos_token_id, supervised.tolist())
            self.assertTrue(torch.equal(labels[-len(supervised):], supervised))
            self.assertTrue(torch.equal(input_ids[-len(supervised):], supervised))
            self.assertTrue((labels[:-len(supervised)] == -100).all())
            self.assertTrue((batch["labels"][index][~unpadded] == -100).all())


class TestReporterRegression(unittest.TestCase):
    def test_gib_and_reporter_total_memory_fix(self) -> None:
        import inspect

        from src import train as train_module

        self.assertEqual(train_module.gib(1024**3), 1.0)
        source = inspect.getsource(train_module.save_run_records)
        self.assertNotIn("total_memory()", source, "reporter must read the attribute, not call it")


if __name__ == "__main__":
    unittest.main()
