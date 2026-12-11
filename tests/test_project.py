import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from coco_seg.config import assert_resume_compatible, load_config, validate
from coco_seg.data import CocoBinaryDataset
from coco_seg.runtime import read_checkpoint
from coco_seg.train import run_epoch, segmentation_loss, train
from coco_seg.visuals import preview_indices

ROOT = Path(__file__).resolve().parents[1]


def uncompressed_rle(mask):
    counts, previous, count = [], 0, 0
    for pixel in mask.ravel(order="F"):
        if pixel == previous:
            count += 1
        else:
            counts.append(count)
            previous, count = int(pixel), 1
    counts.append(count)
    return {"size": list(mask.shape), "counts": counts}


class ProjectTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "outputs").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "outputs")
        self.root = Path(self.temp.name)
        self.size = 32
        images = []
        for i in range(1, 5):
            value = np.random.default_rng(i).integers(0, 255, (32, 32, 3), dtype=np.uint8)
            filename = f"{i}.png"
            Image.fromarray(value).save(self.root / filename)
            images.append({"id": i, "file_name": filename, "height": 32, "width": 32})
        self.crowd = np.zeros((32, 32), dtype=np.uint8)
        self.crowd[15:22, 18:25] = 1
        compressed = mask_utils.encode(np.asfortranarray(self.crowd))
        compressed["counts"] = compressed["counts"].decode("ascii")
        annotations = [
            {"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
             "segmentation": [[1, 1, 12, 1, 12, 12, 1, 12]]},
            {"id": 2, "image_id": 1, "category_id": 1, "iscrowd": 0,
             "segmentation": [[8, 8, 16, 8, 16, 16, 8, 16]]},
            {"id": 3, "image_id": 1, "category_id": 18, "iscrowd": 1, "segmentation": compressed},
            {"id": 4, "image_id": 2, "category_id": 1, "iscrowd": 1,
             "segmentation": uncompressed_rle(self.crowd)},
        ]
        self.annotations = self.root / "annotations.json"
        self.annotations.write_text(json.dumps({"images": images, "annotations": annotations,
                                               "categories": [{"id": 1, "name": "person"},
                                                              {"id": 18, "name": "dog"}]}), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def dataset(self, classes=("person",), flip=0, size=(32, 32)):
        return CocoBinaryDataset(self.root, self.annotations, list(classes), size, flip)

    def config(self):
        c = load_config(ROOT / "configs" / "coco.yaml")
        for split in ("train", "val"):
            c["data"][f"{split}_images"] = str(self.root)
            c["data"][f"{split}_annotations"] = str(self.annotations)
        c["data"]["input_size"] = [32, 32]
        c["model"]["base_channels"] = 8
        c["training"].update(device="cpu", num_workers=0, batch_size=2, epochs=2, amp=False,
                              deterministic=True, max_train_batches=1, max_val_batches=1)
        c["output"]["root"] = str(self.root / "runs")
        c["output"]["preview_samples"] = 2
        return c

    def test_union_rle_negative_and_joint_flip(self):
        ds = self.dataset()
        union = self.dataset(("person", "dog"))
        expected = np.zeros((32, 32), dtype=np.uint8)
        expected[1:12, 1:12] = 1
        expected[8:16, 8:16] = 1
        np.testing.assert_array_equal(ds.mask(1), expected)
        np.testing.assert_array_equal(union.mask(1), expected | self.crowd)
        np.testing.assert_array_equal(ds.mask(2), self.crowd)
        self.assertEqual(len(ds), 4)
        self.assertEqual(ds.mask(3).sum(), 0)
        original_image, original_mask = ds[0]
        flipped_image, flipped_mask = self.dataset(flip=1)[0]
        torch.testing.assert_close(flipped_image, original_image.flip(-1))
        torch.testing.assert_close(flipped_mask, original_mask.flip(-1))
        resized_mask = self.dataset(size=(64, 64))[0][1]
        self.assertEqual(set(resized_mask.unique().tolist()), {0.0, 1.0})
        with self.assertRaises(ValueError):
            self.dataset(("unknown",))

    def test_empty_masks_have_finite_loss_and_gradient(self):
        logits = torch.zeros(2, 1, 32, 32, requires_grad=True)
        loss = segmentation_loss(logits, torch.zeros_like(logits))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad > 0).all())

    def test_preview_selection_and_legacy_config(self):
        ds = self.dataset(flip=1)
        selected = preview_indices(ds, 2, 42)
        self.assertEqual(selected, preview_indices(ds, 2, 42))
        self.assertEqual(len(selected), 2)
        self.assertTrue(ds.annotations[ds.ids[selected[0]]])
        self.assertFalse(ds.annotations[ds.ids[selected[1]]])
        self.assertEqual(len(set(preview_indices(ds, 16, 42))), len(ds))
        original = ds.get_sample(0, augment=False)
        ds.epoch = 100
        for expected, actual in zip(original, ds.get_sample(0, augment=False)):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        for expected, actual in zip(original, ds[0]):
            torch.testing.assert_close(expected.flip(-1), actual, rtol=0, atol=0)
        config = self.config()
        for key in ("save_loss_plot", "preview_every", "preview_samples"):
            config["output"].pop(key)
        self.assertEqual(validate(config)["output"]["preview_samples"], 4)
        config["output"]["preview_every"] = -1
        with self.assertRaises(ValueError):
            validate(config)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed for AMP overflow test")
    def test_amp_overflow_skips_update_and_reduces_scale(self):
        model = torch.nn.Conv2d(3, 1, 1).cuda()
        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hook = model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda")
        initial_scale = scaler.get_scale()
        dataset = torch.utils.data.TensorDataset(torch.zeros(1, 3, 32, 32), torch.zeros(1, 1, 32, 32))
        config = self.config()["training"]
        config["amp"] = True
        result = run_epoch(model, torch.utils.data.DataLoader(dataset), torch.device("cuda"),
                           config, optimizer, scaler)
        hook.remove()
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertEqual(result["amp_skipped_steps"], 1)
        self.assertLess(scaler.get_scale(), initial_scale)
        for key, value in initial.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)

    def test_resume_matches_uninterrupted_and_preserves_checkpoints(self):
        config = self.config()
        without_visuals = deepcopy(config)
        without_visuals["output"].update(save_loss_plot=False, preview_every=0)
        uninterrupted = train(without_visuals)
        self.assertFalse((uninterrupted / "visuals.json").exists())
        first = deepcopy(config)
        first["training"]["epochs"] = 1
        initial = train(first)
        saved = json.loads((initial / "last.json").read_text())["checkpoint"]
        original_bytes = Path(saved).read_bytes()
        resumed = train(config, saved)
        initial_visuals = json.loads((initial / "visuals.json").read_text())
        resumed_visuals = json.loads((resumed / "visuals.json").read_text())
        self.assertEqual(resumed_visuals["history_epochs"], [1, 2])
        for manifest in (initial_visuals, resumed_visuals):
            paths = [manifest["loss_plot"]] + [v["image"] for v in manifest["collages"].values()]
            self.assertEqual(len(paths), 3)
            for path in paths:
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertGreater(min(image.size), 300)
                    image.verify()
        for split in ("train", "val"):
            before = initial_visuals["collages"][split]
            after = resumed_visuals["collages"][split]
            self.assertEqual([x["image_id"] for x in before["examples"]],
                             [x["image_id"] for x in after["examples"]])
            self.assertNotEqual(before["image"], after["image"])
        expected_path = json.loads((uninterrupted / "last.json").read_text())["checkpoint"]
        actual_path = json.loads((resumed / "last.json").read_text())["checkpoint"]
        expected, actual = read_checkpoint(expected_path), read_checkpoint(actual_path)
        self.assertEqual(expected["epoch"], actual["epoch"])
        self.assertEqual(expected["history"], actual["history"])
        self.assertEqual(expected["scheduler"], actual["scheduler"])
        self.assertEqual(expected["scaler"], actual["scaler"])
        for name, value in expected["model"].items():
            torch.testing.assert_close(value, actual["model"][name], rtol=0, atol=0)
        for idx, state in expected["optimizer"]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(value, actual["optimizer"]["state"][idx][name], rtol=0, atol=0)
        torch.testing.assert_close(expected["rng"]["loader"], actual["rng"]["loader"], rtol=0, atol=0)
        self.assertEqual(original_bytes, Path(saved).read_bytes())
        self.assertNotEqual(initial, resumed)
        self.assertEqual(len(list(uninterrupted.glob("checkpoints/*.pt"))), 2)
        changed = deepcopy(config)
        changed["data"]["classes"] = ["dog"]
        with self.assertRaises(ValueError):
            assert_resume_compatible(config, changed)


if __name__ == "__main__":
    unittest.main()
