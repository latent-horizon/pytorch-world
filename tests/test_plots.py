import pytest
import torch

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from torch_world import metrics, plots
from torch_world.envs import PointMass


def test_figures_render():
    images = PointMass(batch_size=4, size=16).reset()
    paths, goals = torch.rand(4, 6, 2), torch.rand(4, 2)
    figures = [
        plots.images(images, ["a"] * 4, ncols=2),
        plots.masks(images[0], (4, 4), {"context": torch.arange(8), "target": torch.tensor([12, 13])}, title="masks"),
        plots.curves({"loss": torch.rand(50).add(0.1).tolist(), "sparse": ([0, 5, 9], [1.0, 0.5, 0.2])}),
        plots.trajectories(paths, goals, background=images),
        plots.distances({"plan": torch.rand(4, 6)}, radius=0.1),
    ]
    for fig in figures:
        assert isinstance(fig, matplotlib.figure.Figure) and fig.axes


def test_result_figures_render():
    images = (torch.rand(3, 3, 8, 8) * 255).to(torch.uint8)
    figures = [
        plots.images(images, rows=["row"], ncols=3),
        plots.bars({"a": {"model": 0.9, "baseline": 0.5}, "b": {"model": 0.7, "baseline": 0.6}}, baseline="baseline"),
        plots.answers(images, ["q ?"] * 3, ["yes", "no", "yes"], ["yes", "yes", "yes"], ncols=3),
        plots.probes(torch.rand(20, 2), torch.rand(20, 2), ["x", "y"]),
        plots.scatter(
            {"probe": {"a": 0.9, "b": 0.5}, "rank": {"a": 30.0, "b": 3.0}, "error": {"a": 0.1}},
            {"a": metrics.success_rate(torch.tensor([1, 1, 0])), "b": 0.25},
            titles={"probe": "ρ = 1.00"},
            logx=("rank",),
            ncols=2,
        ),
    ]
    for fig in figures:
        assert isinstance(fig, matplotlib.figure.Figure) and fig.axes


def test_episodes_animation():
    frames = (torch.rand(3, 4, 3, 8, 8) * 255).to(torch.uint8)
    gif = plots.episodes(frames, success=[True, False, True], titles=["a", "b", "c"], ncols=3)
    assert gif.data[:6] == b"GIF89a" and "image/gif;base64" in gif._repr_html_()


def test_pca_colors_and_video():
    pytest.importorskip("av")
    maps = plots.pca_colors(torch.randn(4, 3, 5, 16), size=(12, 20))
    assert maps.shape == (4, 3, 12, 20) and 0 <= maps.min() and maps.max() <= 1
    mp4 = plots.video(torch.rand(4, 3, 12, 20), maps, fps=2)
    assert b"ftyp" in mp4.data[:16] and "video/mp4;base64" in mp4._repr_html_()


def test_bars_keep_the_axes_wide_with_many_series():
    names = ["SIGReg", "VICReg", "SVReg", "Slow SVReg", "Axis floor", "random actions"]
    groups = {f"task {i}": {n: 0.5 for n in names} for i in range(4)}
    fig = plots.bars(groups, baseline="random actions")
    fig.canvas.draw()
    axes = fig.axes[0].get_window_extent()
    assert axes.width > 0.5 * fig.bbox.width
    legend = fig.legends[0] if fig.legends else fig.axes[0].get_legend()
    assert legend.get_window_extent().width <= fig.bbox.width + 1


def test_latent_maps_render_with_references_and_highlight():
    g = torch.Generator().manual_seed(0)
    positions = torch.rand(200, 2, generator=g)
    latents = {
        row: {"line": positions @ torch.randn(2, 8, generator=g), "noise": torch.randn(200, 8, generator=g)}
        for row in ("maze", "rooms")
    }
    image = torch.ones(3, 16, 16)
    fig = plots.latent_maps(
        latents,
        {row: positions[:, 0] for row in latents},
        references={row: (image, positions) for row in latents},
        notes={"maze": {"line": "ρ 0.9"}},
        highlight={"maze": "line"},
    )
    assert len(fig.axes) == 6
    assert any("ρ 0.9" in t.get_text() for t in fig.axes[1].texts)
    assert abs(plots.participation_ratio(latents["maze"]["line"]) - 2) < 1
