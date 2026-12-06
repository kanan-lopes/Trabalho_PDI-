from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from pdi.models import VLMDetector, parse_response, sequence_logprob


@pytest.mark.parametrize(("response", "expected"), [
    (" REAL \n", "REAL"), ("fake.", "FAKE"), ("REAL or FAKE", None),
    ("The image is FAKE", None), ("", None), ("FAKE\nREAL", None),
])
def test_parse_response(response, expected):
    assert parse_response(response) == expected


def test_sequence_score_sums_conditional_log_probabilities():
    logits = torch.tensor([[[0., 1.], [2., 0.]]])
    assert torch.allclose(sequence_logprob(logits, torch.tensor([[1, 0]])),
                          logits.log_softmax(-1)[0, 0, 1] + logits.log_softmax(-1)[0, 1, 0])


def test_qwen_generation_and_multitoken_score_with_tiny_test_weights():
    device = torch.device("cpu")
    torch.set_num_threads(2)
    config = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                         rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
                         bos_token_id=0, eos_token_id=1, pad_token_id=0),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                           patch_size=2, spatial_merge_size=2, temporal_patch_size=2,
                           fullatt_block_indexes=[0], out_hidden_size=16),
        image_token_id=3, video_token_id=4, vision_start_token_id=2,
    )
    detector = VLMDetector.__new__(VLMDetector)
    detector.device = device
    detector.model = Qwen2_5_VLForConditionalGeneration(config).eval()
    detector.max_new_tokens = 2

    class TestTokenizer:
        def __call__(self, label, **kwargs):
            return SimpleNamespace(input_ids={"REAL": [7], "FAKE": [8, 9]}[label])

        def decode(self, tokens):
            return {(7,): "REAL", (8, 9): "FAKE"}[tuple(tokens)]

    detector.processor = SimpleNamespace(tokenizer=TestTokenizer(),
                                         batch_decode=lambda ids, **kw: [str(ids.tolist())])
    inputs = {"input_ids": torch.tensor([[0, 2, 3, 5, 6]]),
              "attention_mask": torch.ones((1, 5), dtype=torch.long),
              "image_grid_thw": torch.tensor([[1, 2, 2]]),
              "pixel_values": torch.zeros((4, 24))}
    with torch.inference_mode():
        label, raw, _ = detector.classify(inputs)
        assert isinstance(raw, str) and label is None
        assert 0 <= detector.score(inputs) <= 1


def test_score_failure_preserves_the_generated_classification(monkeypatch):
    detector = VLMDetector.__new__(VLMDetector)
    detector.device = torch.device("cpu")
    detector.separate_score = True
    monkeypatch.setattr(detector, "preprocess", lambda image: image)
    monkeypatch.setattr(detector, "classify", lambda _: ("FAKE", "FAKE", None))

    def out_of_memory(_):
        raise MemoryError("score")

    monkeypatch.setattr(detector, "score", out_of_memory)
    outcome = detector.predict(None)
    assert outcome.prediction == "FAKE"
    assert outcome.fake_score is None
    assert outcome.score_error == "MemoryError: score"
