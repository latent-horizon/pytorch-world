import pytest
import torch

from torch_world.losses import SIGReg, SVReg, VICReg, check_regularizer, info_nce, koleo, slowness


def reference_sigreg(proj, A, knots=17):
    t = torch.linspace(0, 3, knots)
    dt = 3 / (knots - 1)
    weights = torch.full((knots,), 2 * dt)
    weights[[0, -1]] = dt
    window = torch.exp(-t.square() / 2.0)
    x_t = (proj @ A).unsqueeze(-1) * t
    err = (x_t.cos().mean(-3) - window).square() + x_t.sin().mean(-3).square()
    return ((err @ (weights * window)) * proj.size(-2)).mean()


def test_sigreg_matches_reference():
    x = torch.randn(3, 64, 10)
    g = torch.Generator().manual_seed(7)
    A = torch.randn(10, 128, generator=torch.Generator().manual_seed(7))
    assert torch.allclose(SIGReg(128)(x, generator=g), reference_sigreg(x, A / A.norm(dim=0)), atol=1e-5)


def test_sigreg_prefers_isotropic_gaussian():
    sigreg = SIGReg(256)
    gaussian = sigreg(torch.randn(2048, 16))
    collapsed = sigreg(torch.randn(2048, 1).expand(-1, 16) * 0.1)
    shifted = sigreg(torch.randn(2048, 16) + 2)
    assert gaussian < 0.1 * collapsed and gaussian < 0.1 * shifted


def test_info_nce():
    a = torch.eye(8)
    assert info_nce(a, a, 0.01) < 1e-3
    b = torch.randn(8, 4)
    assert torch.allclose(info_nce(a[:, :4], b), info_nce(b, a[:, :4]))


def test_koleo_prefers_spread_embeddings():
    spread = koleo(torch.eye(8))
    clustered = koleo(torch.eye(8) + 10 * torch.ones(8, 8))
    assert spread < clustered


def test_koleo_uses_each_nearest_neighbor():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    distance = torch.tensor([(0.4**2 + 0.8**2) ** 0.5, (0.6**2 + 0.2**2) ** 0.5, (0.6**2 + 0.2**2) ** 0.5])
    assert torch.allclose(koleo(x), -torch.log(distance).mean(), atol=1e-5)


@pytest.mark.parametrize("regularizer", [SIGReg(256), SVReg(256), VICReg()], ids=lambda r: type(r).__name__)
def test_regularizers_meet_the_contract(regularizer):
    values = check_regularizer(regularizer)
    assert values["spread"] < 0.1 * values["collapsed"]


def test_check_regularizer_rejects_a_penalty_blind_to_collapse():
    with pytest.raises(AssertionError, match="collapsed"):
        check_regularizer(lambda x: 0 * x.sum())


def test_svreg_is_a_floor_on_every_direction():
    g = torch.Generator().manual_seed(0)
    wide = 3 * torch.randn(4096, 8, generator=g)
    assert SVReg(128)(wide) == 0
    narrow = 0.5 * torch.randn(4096, 8, generator=g)
    assert torch.allclose(SVReg(128)(narrow), torch.tensor(0.25), atol=0.01)
    copies = torch.randn(4096, 1, generator=g).expand(-1, 8) * 3
    assert VICReg(cov_coeff=0)(copies) == 0 and SVReg(512)(copies) > 0.05


def test_slowness_is_scale_free():
    g = torch.Generator().manual_seed(0)
    steady = torch.randn(16, 1, 4, generator=g).expand(-1, 8, -1)
    assert slowness(steady) == 0
    noise = torch.randn(16, 8, 4, generator=g)
    assert torch.allclose(slowness(noise), slowness(100 * noise)) and 0.8 < slowness(noise) < 1.2
