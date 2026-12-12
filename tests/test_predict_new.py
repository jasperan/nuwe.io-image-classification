import json
import types

import numpy as np


def test_tta_predict_writes_target_predictions_with_compatible_image_keys(
    tmp_path, monkeypatch, fake_inference_modules
):
    class FakeYOLO:
        def __init__(self, model_path):
            self.model_path = model_path

    module = fake_inference_modules("predict_new", FakeYOLO, with_pil=True)
    monkeypatch.setattr(module, "predict_with_tta", lambda model, image_path, imgsz=640: np.array([0.1, 0.7, 0.2]))
    (tmp_path / "test.csv").write_text("path_img\nall_imgs/sample.jpg\n", encoding="utf-8")
    output_path = tmp_path / "predictions_tta.json"

    module.predict("model.pt", str(tmp_path), str(output_path))

    assert json.loads(output_path.read_text(encoding="utf-8")) == {"target": {"sample.jpg": 1}}


def test_tta_averages_the_original_and_the_mirrored_image_at_every_scale(tmp_path, fake_inference_modules):
    from PIL import Image

    original = Image.new("RGB", (4, 2), (0, 0, 0))
    original.putpixel((0, 0), (255, 0, 0))
    mirrored = original.transpose(Image.FLIP_LEFT_RIGHT)
    assert original.tobytes() != mirrored.tobytes()
    image_path = tmp_path / "asymmetric.png"
    original.save(image_path)

    class FakeTensor:
        def __init__(self, values):
            self.values = np.array(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    calls = []

    class FakeYOLO:
        def __call__(self, source, imgsz, verbose=False):
            calls.append((source.tobytes(), imgsz))
            probs = [0.6, 0.2, 0.2] if source.tobytes() == original.tobytes() else [0.0, 0.2, 0.8]
            return [types.SimpleNamespace(probs=types.SimpleNamespace(data=FakeTensor(probs)))]

    module = fake_inference_modules("predict_new", FakeYOLO)

    averaged = module.predict_with_tta(FakeYOLO(), str(image_path), imgsz=640)

    expected_sizes = {int(640 * scale) for scale in module.TTA_SCALES}
    assert len(expected_sizes) > 1, "TTA must run at more than one scale"
    assert {size for _, size in calls} == expected_sizes
    for size in expected_sizes:
        assert sorted(image for image, called_size in calls if called_size == size) == sorted(
            [original.tobytes(), mirrored.tobytes()]
        )
    assert np.allclose(averaged, [0.3, 0.2, 0.5])
