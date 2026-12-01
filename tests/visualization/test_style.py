import os
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pytest
from toolbox.visualization.style import apply_style, get_palette, save_figure


class TestApplyStyle:
    def test_runs_without_error(self):
        apply_style()

    def test_enables_grid(self):
        apply_style()
        assert plt.rcParams["axes.grid"] is True


class TestGetPalette:
    def test_returns_n_colors(self):
        assert len(get_palette(4)) == 4

    def test_is_consistent(self):
        assert get_palette(3) == get_palette(3)

    def test_more_than_base_palette(self):
        assert len(get_palette(25)) == 25

    @pytest.mark.parametrize("n", [0, -1])
    def test_invalid_n_raises(self, n):
        with pytest.raises(ValueError):
            get_palette(n)


class TestSaveFigure:
    def test_static_saves_png(self, tmp_path):
        fig, _ = plt.subplots()
        path = save_figure(fig, "static", str(tmp_path), "chart")
        assert path.endswith("chart.png")
        assert os.path.exists(path)

    def test_interactive_saves_html(self, tmp_path):
        fig = go.Figure(go.Bar(x=[1, 2], y=[3, 4]))
        path = save_figure(fig, "interactive", str(tmp_path), "chart")
        assert path.endswith("chart.html")
        assert os.path.exists(path)

    def test_creates_missing_directory(self, tmp_path):
        fig, _ = plt.subplots()
        target = tmp_path / "does" / "not" / "exist"
        save_figure(fig, "static", str(target), "chart")
        assert target.exists()

    def test_unknown_backend_raises(self, tmp_path):
        fig, _ = plt.subplots()
        with pytest.raises(ValueError):
            save_figure(fig, "hologram", str(tmp_path), "chart")