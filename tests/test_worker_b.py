import sys
import types

import numpy as np
import pytest

from kaggle_attribution.config import ProxyModelConfig
from kaggle_attribution.config import WorkerBConfig
from kaggle_attribution.contracts import balanced_accuracy_score
from kaggle_attribution.contracts import PassageSample
from kaggle_attribution.oof import StratifiedFoldAssigner
from kaggle_attribution.workers.worker_b import HuggingFaceCausalLMBackend
from kaggle_attribution.workers.worker_b import LikelihoodProxyWorker
from kaggle_attribution.workers.worker_b import NGramLanguageModelBackend
from kaggle_attribution.workers.worker_b import OpenAICompatibleLogprobsBackend
from kaggle_attribution.workers.worker_b import summarize_token_logprobs


def test_summarize_token_logprobs_extracts_surprisal_and_burstiness() -> None:
    flat_lp = [-0.2] * 32
    bursty_lp = [-0.1] * 16 + [-5.0] * 16

    feat_flat = summarize_token_logprobs(flat_lp, token_ranks=[0] * 32)
    feat_bursty = summarize_token_logprobs(
        bursty_lp, token_ranks=[0] * 16 + [12] * 16
    )

    assert feat_flat.shape == (10,)
    assert feat_bursty[0] > feat_flat[0]  # higher mean surprisal
    assert feat_bursty[5] > feat_flat[5]  # higher window burstiness
    assert feat_flat[9] == pytest.approx(1.0)  # top1 hit rate
    assert feat_bursty[9] == pytest.approx(0.5)


def test_ngram_backend_scores_matching_distribution_higher() -> None:
    train = [
        PassageSample("h0", "the quirky cat jumped across muddy fences", 0),
        PassageSample("h1", "my neighbor baked fresh sourdough bread", 0),
        PassageSample("a0", "furthermore optimal efficiency facilitates", 1),
        PassageSample("a1", "moreover systematic frameworks facilitate", 1),
    ]
    backend_h = NGramLanguageModelBackend(proxy_index=0, smoothing=0.5)
    backend_a = NGramLanguageModelBackend(proxy_index=1, smoothing=0.5)
    backend_h.fit(train, np.array([0, 0, 1, 1]))
    backend_a.fit(train, np.array([0, 0, 1, 1]))

    test_ai = ["furthermore systematic efficiency facilitates"]
    feats_h = backend_h.score_texts(test_ai)
    feats_a = backend_a.score_texts(test_ai)
    assert feats_a[0, 0] < feats_h[0, 0]  # lower surprisal under matching LM


def test_openai_compatible_backend_parses_mock_response() -> None:
    class _FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "logprobs": {
                            "token_logprobs": [None, -0.3, -1.2, -0.4],
                        }
                    }
                ]
            }

    class _FakeSession:
        def post(self, url: str, json: dict, headers: dict, timeout: float):
            assert url.endswith("/v1/completions")
            assert json["echo"] is True
            assert json["logprobs"] == 1
            return _FakeResponse()

    proxy = ProxyModelConfig(
        name="proxy_http",
        model_id="qwen-7b",
        api_url="http://localhost:8000",
    )
    backend = OpenAICompatibleLogprobsBackend(
        proxy=proxy, session=_FakeSession(), timeout_seconds=5.0
    )
    feats = backend.score_texts(["sample text for proxy scoring"])
    assert feats.shape == (1, 10)
    assert feats[0, 0] == pytest.approx((0.3 + 1.2 + 0.4) / 3.0)


def test_worker_b_oof_and_test_pipeline() -> None:
    samples = []
    for i in range(24):
        if i % 2 == 0:
            text = (
                f"yeah i grabbed coffee near stop {i} and waited outside, "
                "honestly kinda cold out there today."
            )
            label = 0
        else:
            text = (
                f"Furthermore systematic optimization in module {i} "
                "consistently enhances throughput and calibration."
            )
            label = 1
        samples.append(PassageSample(f"b{i}", text, label))

    folds = StratifiedFoldAssigner(n_folds=3, seed=42).assign(samples)
    cfg = WorkerBConfig(
        backend="ngram",
        proxy_models=[
            ProxyModelConfig("proxy_0", "mock-0"),
            ProxyModelConfig("proxy_1", "mock-1"),
        ],
        l2_reg=0.5,
    )
    worker = LikelihoodProxyWorker(config=cfg, num_classes=2)
    oof_out, test_out = worker.fit_and_predict_oof(
        train_samples=samples,
        fold_assignments=folds,
        test_samples=[
            PassageSample("t0", "grabbed coffee near the stop today"),
            PassageSample(
                "t1", "Furthermore systematic optimization enhances throughput"
            ),
        ],
    )
    assert oof_out.worker_name == "worker_b"
    assert oof_out.probabilities.shape == (24, 2)
    assert oof_out.aux_features is not None
    y_true = np.array([s.label for s in samples])
    bacc = balanced_accuracy_score(
        y_true, np.argmax(oof_out.probabilities, axis=1), 2
    )
    assert bacc >= 0.75
    assert test_out is not None
    assert test_out.probabilities.shape == (2, 2)


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self.arr = np.asarray(arr)

    @property
    def shape(self):
        return self.arr.shape

    def to(self, dev):
        del dev
        return self

    def unsqueeze(self, dim: int):
        return _FakeTensor(np.expand_dims(self.arr, axis=dim))

    def squeeze(self, dim: int):
        return _FakeTensor(np.squeeze(self.arr, axis=dim))

    def bool(self):  # noqa: A003
        return _FakeTensor(self.arr.astype(bool))

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.arr.tolist()

    def sum(self, dim: int = -1):  # noqa: A003
        return _FakeTensor(np.sum(self.arr, axis=dim))

    def __getitem__(self, item):
        key = item.arr if isinstance(item, _FakeTensor) else item
        return _FakeTensor(self.arr[key])

    def __gt__(self, other):
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr > rhs)


class _FakeBatch(dict):
    def to(self, dev):
        del dev
        return self


class _FakeHFModel:
    def parameters(self):
        return iter([types.SimpleNamespace(device="cpu")])

    def to(self, dev):
        del dev
        return self

    def eval(self):  # noqa: A003
        return self

    def __call__(self, **kwargs):
        bsz, seq_len = kwargs["input_ids"].shape
        logits = np.zeros((bsz, seq_len, 4), dtype=np.float64)
        logits[:, :, 1] = 2.0
        return types.SimpleNamespace(logits=_FakeTensor(logits))


class _FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"

    def __call__(self, texts, **kwargs):
        del kwargs
        n = len(texts)
        return _FakeBatch(
            {
                "input_ids": _FakeTensor(
                    np.tile(np.array([[0, 1, 2, 1]]), (n, 1))
                ),
                "attention_mask": _FakeTensor(
                    np.tile(np.array([[1, 1, 1, 1]]), (n, 1))
                ),
            }
        )


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def test_huggingface_backend_batch_scoring_with_mock_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.no_grad = lambda: _NoGrad()
    fake_torch.log_softmax = lambda tensor, dim=-1: _FakeTensor(
        tensor.arr - np.log(np.sum(np.exp(tensor.arr), axis=dim, keepdims=True))
    )
    fake_torch.gather = lambda tensor, dim, idx: _FakeTensor(
        np.take_along_axis(tensor.arr, idx.arr, axis=dim)
    )

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda _: _FakeTokenizer()
    )
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: _FakeHFModel()
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    backend = HuggingFaceCausalLMBackend(model_id="fake/model", batch_size=2)
    feats = backend.score_texts(["hello one", "hello two", "hello three"])
    assert feats.shape == (3, 10)
    assert np.all(np.isfinite(feats))


def test_worker_b_invalid_backend_and_missing_url() -> None:
    with pytest.raises(ValueError, match="api_url"):
        OpenAICompatibleLogprobsBackend(
            ProxyModelConfig("bad", "id", api_url=None)
        )

    worker = LikelihoodProxyWorker(
        config=WorkerBConfig(backend="unknown_backend"),
        num_classes=2,
    )
    with pytest.raises(ValueError, match="Unsupported"):
        worker._build_scorers()
