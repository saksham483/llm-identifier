import sys
import types

import numpy as np
import pytest

from kaggle_attribution.config import WorkerCConfig
from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.oof import StratifiedFoldAssigner
from kaggle_attribution.workers.worker_c import DiscourseFeatureExtractor
from kaggle_attribution.workers.worker_c import ToneTransformerWorker


class _Arr:
    def __init__(self, data: np.ndarray) -> None:
        self.data = np.asarray(data, dtype=np.float32)

    def to(self, dev):
        del dev
        return self

    def unsqueeze(self, dim: int):
        return _Arr(np.expand_dims(self.data, axis=dim))

    def float(self):  # noqa: A003
        return self

    def sum(self, dim: int = -1):  # noqa: A003
        return _Arr(np.sum(self.data, axis=dim))

    def clamp(self, min: float = 0.0):  # noqa: A002
        return _Arr(np.maximum(self.data, min))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def __mul__(self, other):
        rhs = other.data if isinstance(other, _Arr) else other
        return _Arr(self.data * rhs)

    def __truediv__(self, other):
        rhs = other.data if isinstance(other, _Arr) else other
        return _Arr(self.data / rhs)


class _FakeBatch(dict):
    def to(self, dev):
        del dev
        return self


class _FakeEncoder:
    config = types.SimpleNamespace(hidden_size=8)

    def to(self, dev):
        del dev
        return self

    def eval(self):  # noqa: A003
        return self

    def parameters(self):
        return iter([types.SimpleNamespace(device="cpu")])

    def __call__(self, **kwargs):
        bsz, seq = kwargs["input_ids"].data.shape
        hidden = np.ones((bsz, seq, 8), dtype=np.float32) * 0.25
        return types.SimpleNamespace(last_hidden_state=_Arr(hidden))


class _FakeTokenizer:
    def __call__(self, texts, **kwargs):
        del kwargs
        n = len(texts)
        return _FakeBatch(
            {
                "input_ids": _Arr(np.ones((n, 4))),
                "attention_mask": _Arr(np.ones((n, 4))),
            }
        )


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def test_discourse_extractor_detects_ai_tone_markers() -> None:
    extractor = DiscourseFeatureExtractor(vocab_dim=64)
    ai_text = (
        "Certainly! I would be happy to help you explore this nuanced topic. "
        "It is important to note that furthermore we can leverage a "
        "comprehensive framework. Let me know if you need anything else!"
    )
    human_text = (
        "yeah i tried fixing the bike chain yesterday, tbh it snapped again "
        "halfway up the hill lol."
    )
    feats = extractor.transform_batch([ai_text, human_text])
    assert feats.shape[0] == 2
    assert feats[0, 0] > feats[1, 0]
    assert feats[0, 1] > feats[1, 1]
    assert feats[1, 2] > feats[0, 2]


def test_worker_c_discourse_backend_oof_and_test() -> None:
    samples = []
    for i in range(24):
        if i % 2 == 0:
            text = (
                f"honestly i kinda forgot about ticket {i}, gonna check "
                "later tonight maybe."
            )
            label = 0
        else:
            text = (
                f"Certainly! Here is a comprehensive breakdown for item {i}. "
                "Furthermore, it is important to note the nuanced trade-offs."
            )
            label = 1
        samples.append(PassageSample(f"c{i}", text, label))

    folds = StratifiedFoldAssigner(n_folds=3, seed=42).assign(samples)
    worker = ToneTransformerWorker(
        config=WorkerCConfig(backend="discourse", contrastive_weight=0.3),
        num_classes=2,
    )
    oof_out, test_out = worker.fit_and_predict_oof(
        train_samples=samples,
        fold_assignments=folds,
        test_samples=[
            PassageSample("tc0", "honestly kinda tired gonna sleep"),
            PassageSample(
                "tc1",
                "Certainly! Furthermore it is important to note this item.",
            ),
        ],
    )
    assert oof_out.worker_name == "worker_c"
    assert oof_out.probabilities.shape == (24, 2)
    assert oof_out.aux_features is not None
    y_true = np.array([s.label for s in samples])
    bacc = balanced_accuracy_score(
        y_true, np.argmax(oof_out.probabilities, axis=1), 2
    )
    assert bacc >= 0.85
    assert test_out is not None
    assert np.argmax(test_out.probabilities[0]) == 0
    assert np.argmax(test_out.probabilities[1]) == 1


def test_worker_c_deberta_lora_backend_contract_with_mock_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.no_grad = lambda: _NoGrad()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda _: _FakeTokenizer()
    )
    fake_tf.AutoModel = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: _FakeEncoder()
    )

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kwargs: kwargs
    fake_peft.TaskType = types.SimpleNamespace(FEATURE_EXTRACTION="FEAT")
    fake_peft.get_peft_model = lambda model, cfg: model

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    samples = [
        PassageSample(f"d{i}", f"text sample {i}", label=i % 2)
        for i in range(6)
    ]
    folds = np.array([0, 0, 1, 1, 2, 2])
    worker = ToneTransformerWorker(
        config=WorkerCConfig(
            backend="deberta_lora", use_lora=True, batch_size=2, epochs=1
        ),
        num_classes=2,
    )
    oof_out, test_out = worker.fit_and_predict_oof(
        samples, folds, test_samples=[PassageSample("td0", "test text")]
    )
    assert oof_out.probabilities.shape == (6, 2)
    assert test_out is not None
    assert test_out.probabilities.shape == (1, 2)
