"""Anneau vert, surface du fruit et modèle à deux vues, sur images synthétiques."""

import numpy as np
import pytest
from PIL import Image

import extract_features
import paired_data
from paired_model import FUSIONS, TwoViewNet

torch = pytest.importorskip("torch")


def synthetic_view(path, cx=360, cy=240, ring_r=150, fruit_r=60, size=(720, 480)):
    """Vue d'opercule : fond sombre, anneau vert de 3 px, fruit clair au centre."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    img = np.full((h, w, 3), 15, dtype=np.uint8)
    img[np.abs(d - ring_r) <= 1.5] = (0, 220, 0)
    img[d <= fruit_r] = (190, 140, 90)
    Image.fromarray(img).save(path)
    return path


def test_green_ring_roi(tmp_path):
    cx, cy, r, n = paired_data.detect_roi(synthetic_view(tmp_path / "a.png", cx=300, cy=250, ring_r=140))
    assert n > paired_data.MIN_GREEN_PX
    assert abs(cx - 300) < 0.5 and abs(cy - 250) < 0.5 and abs(r - 140) < 1.0


def test_missing_ring_falls_back_to_central_disk(tmp_path):
    path = tmp_path / "noir.png"
    Image.new("RGB", (720, 480), (15, 15, 15)).save(path)
    cx, cy, r, n = paired_data.detect_roi(path)
    assert (cx, cy, n) == (360, 240, 0) and r == pytest.approx(0.30 * 480)


def test_fruit_area_grows_with_fruit_size(tmp_path):
    small = extract_features.image_area(synthetic_view(tmp_path / "s.png", fruit_r=40))
    large = extract_features.image_area(synthetic_view(tmp_path / "l.png", fruit_r=80))
    inner = (150 * 0.90) ** 2
    assert small == pytest.approx(40 ** 2 / inner, rel=0.05)
    assert large == pytest.approx(80 ** 2 / inner, rel=0.05)


def test_roi_crop_is_square_and_centered(tmp_path):
    path = synthetic_view(tmp_path / "c.png", cx=300, cy=250, ring_r=100)
    roi = paired_data.detect_roi(path)[:3]
    crop = paired_data.crop_roi_image(path, roi)
    assert crop.size[0] == crop.size[1] == pytest.approx(2 * 100 * paired_data.ROI_MARGIN, abs=3)
    centre = np.asarray(crop)[crop.size[1] // 2, crop.size[0] // 2]
    assert tuple(centre) == (190, 140, 90), "le fruit est au centre du recadrage"


@pytest.mark.parametrize("fusion", FUSIONS)
def test_two_view_net_output_shape(fusion):
    torch.manual_seed(0)
    net = TwoViewNet(num_classes=4, fusion=fusion, pretrained=False).eval()
    with torch.no_grad():
        out = net(torch.randn(3, 2, 3, 64, 64))
    assert out.shape == (3, 4)


def test_masked_view_is_ignored_by_concat_fusion():
    # resnet18 non entraîné : un MobileNet non entraîné donne une sortie quasi constante en mode
    # évaluation, ce qui rendrait la seconde assertion impossible à vérifier.
    torch.manual_seed(0)
    net = TwoViewNet(arch="resnet18", num_classes=4, fusion="concat", pretrained=False).eval()
    x = torch.randn(2, 2, 3, 64, 64)
    mask = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    x_other = x.clone()
    x_other[:, 1] = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(net(x, mask), net(x_other, mask), atol=1e-6)
        assert not torch.allclose(net(x), net(x_other), atol=1e-4), "sans masque, la vue du dessous compte"
