import pytest
import torch

from src.models import PRETRAINED_WEIGHTS, build_model


def test_deit_head_dropout_matches_the_dropout_trial():
    model = build_model("deit_tiny", pretrained=False, num_outputs=4, head_dropout=0.1)
    assert model.head_drop.p == 0.1
    assert model.head.out_features == 4


def test_distilled_deit_averages_ordinal_logits_in_training_and_evaluation():
    name = "deit_tiny_distilled"
    assert PRETRAINED_WEIGHTS[name] == "deit_tiny_distilled_patch16_224.fb_in1k"
    model = build_model(name, pretrained=False, num_outputs=4)
    assert model.head.out_features == model.head_dist.out_features == 4

    with torch.inference_mode():
        features = model.forward_features(torch.zeros(1, 3, 224, 224))
        expected = (model.head(features[:, 0]) + model.head_dist(features[:, 1])) / 2
        for training in (True, False):
            model.train(training)
            logits = model.forward_head(features)
            assert logits.shape == (1, 4)
            torch.testing.assert_close(logits, expected)


@pytest.fixture
def forbid_torchvision_weights(monkeypatch):
    def unexpected_download(*args, **kwargs):
        raise AssertionError("Untrained model attempted to load weights")

    monkeypatch.setattr("torchvision.models._api.load_state_dict_from_url", unexpected_download)


def test_resnet18_returns_five_logits_without_download(forbid_torchvision_weights):
    model = build_model("resnet18", pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 5)


@pytest.mark.parametrize(
    ("name", "weights"),
    [
        ("mobilenet_v3_small", "MobileNet_V3_Small_Weights.IMAGENET1K_V1"),
        ("efficientnet_b0", "EfficientNet_B0_Weights.IMAGENET1K_V1"),
        ("deit_tiny", "deit_tiny_patch16_224.fb_in1k"),
    ],
)
def test_adapter_returns_five_logits_without_download(name, weights, forbid_torchvision_weights):
    assert PRETRAINED_WEIGHTS[name] == weights
    model = build_model(name, pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 5)
