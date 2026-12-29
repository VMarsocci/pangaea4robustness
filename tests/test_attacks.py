"""Sanity tests for the attacks in pangaea/engine/adv_evaluator.py on tiny synthetic models (CPU, seconds).

Run: python -m pytest tests/test_attacks.py -q
"""
import pytest
import torch
import torch.nn as nn

from pangaea.engine.adv_evaluator import APGD, IFGSM, PGD, build_attack, perform_attack

EPS = 0.1


class ToyCls(nn.Module):
    """dict{'optical': (N,C,T,H,W)} -> (N,K), with a `finetune` gate like pangaea decoders."""

    def __init__(self, c=4, k=5):
        super().__init__()
        self.finetune = False
        self.net = nn.Sequential(nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(16, k))

    def forward(self, img, output_shape=None):
        x = img["optical"][:, :, 0]
        if not self.finetune:
            with torch.no_grad():
                return self.net(x)
        return self.net(x)


class ToySeg(nn.Module):
    def __init__(self, c=4, k=3):
        super().__init__()
        self.finetune = False
        self.net = nn.Sequential(nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, k, 1))

    def forward(self, img, output_shape=None):
        return self.net(img["optical"][:, :, 0])


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def cls_batch(n=32):
    return {"optical": torch.randn(n, 4, 1, 8, 8)}, torch.randint(0, 5, (n,))


def seg_batch(n=4):
    y = torch.randint(0, 3, (n, 8, 8))
    y[:, 0, :] = -1  # ignored row
    return {"optical": torch.randn(n, 4, 1, 8, 8)}, y


@pytest.mark.parametrize("name", ["fgsm", "ifgsm", "mi-fgsm", "pgd", "apgd"])
@pytest.mark.parametrize("task", ["cls", "seg"])
def test_budget_shape_and_flags(name, task):
    model = (ToyCls() if task == "cls" else ToySeg()).eval()
    x, y = cls_batch() if task == "cls" else seg_batch()
    crit = nn.CrossEntropyLoss(ignore_index=-1)
    req = [p.requires_grad for p in model.parameters()]
    adv = perform_attack(name, model, EPS, 1.0, "cpu", x, y, crit, {"steps": 10} if name != "fgsm" else None)
    assert adv["optical"].shape == x["optical"].shape
    assert (adv["optical"] - x["optical"]).abs().max() <= EPS + 1e-6
    assert (adv["optical"] - x["optical"]).abs().max() > 0
    assert model.finetune is False
    assert [p.requires_grad for p in model.parameters()] == req


def test_pgd_default_alpha_scales_with_eps():
    assert PGD(ToyCls(), epsilon=0.1, steps=20).alpha == pytest.approx(0.0125)
    assert PGD(ToyCls(), epsilon=0.01, steps=20).alpha == pytest.approx(0.00125)
    assert build_attack("pgd", ToyCls(), 0.1, 1.0, "cpu", {"alpha": 0.05}).alpha == 0.05


def _loss(model, x, y):
    with torch.no_grad():
        return nn.functional.cross_entropy(model(x), y, reduction="none")


def test_pgd_and_apgd_at_least_as_strong_as_ifgsm():
    model = ToyCls().eval()
    model.finetune = True
    x, y = cls_batch(128)
    crit = nn.CrossEntropyLoss()
    l_if = _loss(model, IFGSM(model, EPS, steps=20).perturb(x, y, crit), y).mean()
    l_pgd = _loss(model, PGD(model, EPS, steps=20).perturb(x, y, crit), y).mean()
    l_apgd = _loss(model, APGD(model, EPS, steps=50).perturb(x, y, crit), y).mean()
    assert l_pgd >= l_if - 1e-4
    assert l_apgd >= l_if - 1e-4


def test_apgd_matches_reference_apgd_ce():
    """Same model, same inputs, inputs inside [0.25, 0.75] so the reference's [0,1] clamp never binds."""
    autopgd = pytest.importorskip("autoattack.autopgd_base")
    model = ToyCls().eval()
    model.finetune = True
    x = {"optical": 0.25 + 0.5 * torch.rand(256, 4, 1, 8, 8)}
    with torch.no_grad():
        y = model(x).argmax(1)  # clean accuracy 100 % by construction
    eps = 0.03

    ours = APGD(model, eps, steps=100, restarts=1).perturb(x, y, nn.CrossEntropyLoss())
    acc_ours = (model(ours).argmax(1) == y).float().mean().item()

    class Plain(nn.Module):
        def forward(self, z):
            return model({"optical": z.unsqueeze(2)})

    ref = autopgd.APGDAttack(Plain(), n_iter=100, norm="Linf", n_restarts=1, eps=eps, loss="ce", device="cpu", seed=0)
    x_ref = ref.perturb(x["optical"][:, :, 0], y)
    with torch.no_grad():
        acc_ref = (Plain()(x_ref).argmax(1) == y).float().mean().item()
    assert abs(acc_ours - acc_ref) <= 0.03, (acc_ours, acc_ref)


def test_minmax_adversarial_batch():
    """Trainer.adversarial_batch (min-max AT inner step): budget, BN stats untouched, train mode restored."""
    import types
    from pangaea.engine.trainer import Trainer

    model = ToyCls()
    model.net.insert(1, nn.BatchNorm2d(16))
    model.finetune = True
    model.train()
    bn = model.net[1]
    stats_before = bn.running_mean.clone()
    x, y = cls_batch(16)
    for mix in ("replace", "half"):
        fake = types.SimpleNamespace(model=model, device="cpu", criterion=nn.CrossEntropyLoss(),
                                     adv_train={"attack": "pgd", "epsilon": EPS, "kwargs": {"steps": 3}, "mix": mix})
        adv = Trainer.adversarial_batch(fake, x, y)
        d = (adv["optical"] - x["optical"]).abs()
        assert d.max() <= EPS + 1e-6 and d[:8].max() > 0
        if mix == "half":
            assert d[8:].max() == 0
        assert model.training
        assert torch.equal(bn.running_mean, stats_before)


class ToyMM(nn.Module):
    """Two-modality classifier: optical (4 bands) + sar (2 bands)."""

    def __init__(self, k=5):
        super().__init__()
        self.finetune = False
        self.net = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(16, k))

    def forward(self, img, output_shape=None):
        return self.net(torch.cat([img["optical"][:, :, 0], img["sar"][:, :, 0]], 1))


def mm_batch(n=64):
    return {"optical": torch.randn(n, 4, 1, 8, 8), "sar": torch.randn(n, 2, 1, 8, 8)}, torch.randint(0, 5, (n,))


BAND_MASK = {"optical": torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, -1, 1, 1, 1), "sar": torch.zeros(())}


@pytest.mark.parametrize("name", ["fgsm", "ifgsm", "mi-fgsm", "pgd", "apgd"])
def test_restricted_attack_only_touches_allowed_entries(name):
    model = ToyMM().eval()
    x, y = mm_batch()
    adv = perform_attack(name, model, EPS, 1.0, "cpu", x, y, nn.CrossEntropyLoss(),
                         {"steps": 10} if name != "fgsm" else None, perturb_mask=BAND_MASK)
    assert torch.equal(adv["optical"][:, 2:], x["optical"][:, 2:])
    assert torch.equal(adv["sar"], x["sar"])
    d = (adv["optical"][:, :2] - x["optical"][:, :2]).abs()
    assert 0 < d.max() <= EPS + 1e-6
    assert model.finetune is False


@pytest.mark.parametrize("name", ["ifgsm", "pgd", "apgd"])
def test_restricted_attack_at_least_as_strong_as_posthoc_masking(name):
    """Optimising under the restriction must not be weaker than attacking everything and reverting afterwards."""
    model = ToyMM().eval()
    model.finetune = True
    x, y = mm_batch(256)
    crit = nn.CrossEntropyLoss()
    kw = {"steps": 20}
    inside = perform_attack(name, model, EPS, 1.0, "cpu", x, y, crit, kw, perturb_mask=BAND_MASK)
    full = perform_attack(name, model, EPS, 1.0, "cpu", x, y, crit, kw)
    posthoc = {"optical": torch.cat([full["optical"][:, :2], x["optical"][:, 2:]], 1), "sar": x["sar"]}
    assert _loss(model, inside, y).mean() >= _loss(model, posthoc, y).mean() - 1e-4


def test_no_mask_path_unchanged():
    model = ToyCls().eval()
    x, y = cls_batch()
    crit = nn.CrossEntropyLoss()
    a = perform_attack("ifgsm", model, EPS, 1.0, "cpu", x, y, crit, {"steps": 5})
    b = perform_attack("ifgsm", model, EPS, 1.0, "cpu", x, y, crit, {"steps": 5}, perturb_mask={})
    assert torch.allclose(a["optical"], b["optical"])


class ToySegFixed(nn.Module):
    """Segmentation toy that, like a ViT with fixed pos-embeddings, only accepts 8x8 inputs."""

    def __init__(self, c=4, k=3):
        super().__init__()
        self.finetune = False
        self.net = nn.Sequential(nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, k, 1))
        self.pos = nn.Parameter(torch.randn(1, 16, 8, 8) * 0.1)

    def forward(self, img, output_shape=None):
        x = img["optical"][:, :, 0]
        assert x.shape[-2:] == (8, 8)
        return self.net[2](self.net[1](self.net[0](x) + self.pos))


def test_sliding_window_model_matches_evaluator_sliding_inference():
    from pangaea.engine.adv_evaluator import SlidingWindowModel
    from pangaea.engine.evaluator import Evaluator
    model = ToySegFixed().eval()
    x = {"optical": torch.randn(3, 4, 1, 20, 20)}
    with torch.no_grad():
        ref = Evaluator.sliding_inference(model, {k: v.clone() for k, v in x.items()}, 8, output_shape=(20, 20))
        ours = SlidingWindowModel(model, 8)(x, output_shape=(20, 20))
    assert torch.allclose(ref, ours, atol=1e-5)


@pytest.mark.parametrize("chunk", [1, 2, 4])
def test_sliding_window_checkpoint_chunks_are_exact(monkeypatch, chunk):
    """SLIDING_CKPT_CHUNK only trades compute for memory: outputs and input gradients must be unchanged
    (up to float rounding: a different batch size can select a different convolution kernel)."""
    from pangaea.engine.adv_evaluator import SlidingWindowModel
    torch.manual_seed(0)
    model = ToySegFixed().eval()
    x = torch.randn(2, 4, 1, 20, 20)  # 3x3 = 9 crops of 8 px per image
    results = []
    for c in ("0", str(chunk)):
        monkeypatch.setenv("SLIDING_CKPT_CHUNK", c)
        xi = x.clone().requires_grad_(True)
        out = SlidingWindowModel(model, 8)({"optical": xi}, output_shape=(20, 20))
        out.square().mean().backward()
        results.append((out.detach(), xi.grad))
    assert torch.allclose(results[0][0], results[1][0], rtol=1e-5, atol=1e-6)
    assert torch.allclose(results[0][1], results[1][1], rtol=1e-5, atol=1e-9)


def test_full_image_attack_beats_crop_averaging():
    """Attacking the stitched image through SlidingWindowModel must not be weaker (under sliding inference)
    than the old scheme: attack each crop separately, then average the adversarial crops."""
    from pangaea.engine.adv_evaluator import SlidingWindowModel
    model = ToySegFixed().eval()
    sw = SlidingWindowModel(model, 8)
    x = {"optical": torch.randn(1, 4, 1, 20, 20)}
    y = torch.randint(0, 3, (1, 20, 20))
    crit = nn.CrossEntropyLoss(ignore_index=-1)
    kw = {"steps": 20}
    full = perform_attack("pgd", sw, EPS, 1.0, "cpu", x, y, crit, kw)
    assert (full["optical"] - x["optical"]).abs().max() <= EPS + 1e-6
    # old scheme
    grid = torch.linspace(0, 12, 3).round().long().tolist()
    coords = [(h, w) for h in grid for w in grid]
    crops = {"optical": torch.cat([x["optical"][..., h:h + 8, w:w + 8] for h, w in coords])}
    ycrops = torch.cat([y[:, h:h + 8, w:w + 8] for h, w in coords])
    adv_c = perform_attack("pgd", model, EPS, 1.0, "cpu", crops, ycrops, crit, kw)["optical"]
    merged, count = torch.zeros_like(x["optical"]), torch.zeros(20, 20)
    for i, (h, w) in enumerate(coords):
        merged[..., h:h + 8, w:w + 8] += adv_c[i:i + 1]
        count[h:h + 8, w:w + 8] += 1
    old = {"optical": merged / count}

    def loss(img):
        with torch.no_grad():
            return nn.functional.cross_entropy(sw(img, (20, 20)), y).item()
    assert loss(full) >= loss(old) - 1e-4, (loss(full), loss(old))


def test_restricted_full_image_attack_composes():
    from pangaea.engine.adv_evaluator import SlidingWindowModel
    sw = SlidingWindowModel(ToySegFixed().eval(), 8)
    x = {"optical": torch.randn(1, 4, 1, 20, 20)}
    y = torch.randint(0, 3, (1, 20, 20))
    mask = {"optical": torch.tensor([1.0, 0.0, 1.0, 0.0]).view(1, -1, 1, 1, 1)}
    adv = perform_attack("apgd", sw, EPS, 1.0, "cpu", x, y, nn.CrossEntropyLoss(), {"steps": 10}, perturb_mask=mask)
    assert torch.equal(adv["optical"][:, [1, 3]], x["optical"][:, [1, 3]])
    assert 0 < (adv["optical"] - x["optical"]).abs().max() <= EPS + 1e-6


def test_input_gradient_independent_of_param_flags():
    """Attacks freeze all parameters (input gradients only, no weight-gradient memory/compute): the input
    gradient must be identical to the one computed with trainable parameters."""
    from pangaea.engine.adv_evaluator import _loss_and_grad
    model = ToyCls().eval()
    model.finetune = True
    x, y = cls_batch(16)
    crit = nn.CrossEntropyLoss()
    for p in model.parameters():
        p.requires_grad_(True)
    _, l1, g1 = _loss_and_grad(model, x, y, crit, None)
    for p in model.parameters():
        p.requires_grad_(False)
    _, l2, g2 = _loss_and_grad(model, x, y, crit, None)
    assert torch.equal(l1, l2) and torch.allclose(g1["optical"], g2["optical"], atol=0, rtol=0)
    assert all(p.grad is None or p.grad.abs().sum() >= 0 for p in model.parameters())


@pytest.mark.parametrize("name", ["fgsm", "ifgsm", "mi-fgsm", "pgd", "apgd"])
def test_attack_restores_mixed_param_flags_and_leaves_no_weight_grads(name):
    model = ToyCls().eval()
    params = list(model.parameters())
    for i, p in enumerate(params):  # half trainable, half frozen (like a partially frozen encoder)
        p.requires_grad_(i % 2 == 0)
        p.grad = None
    before = [p.requires_grad for p in params]
    x, y = cls_batch()
    perform_attack(name, model, EPS, 1.0, "cpu", x, y, nn.CrossEntropyLoss(),
                   {"steps": 3} if name != "fgsm" else None)
    assert [p.requires_grad for p in params] == before
    assert all(p.grad is None for p in params)  # no weight gradients were computed
