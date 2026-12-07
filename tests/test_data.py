import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bci.data import (
    build_test,
    build_training_dataset,
    build_validation,
    build_validation_folds,
    build_image_dataset,
    ImageBatchSampler,
    JointBatchSampler,
    build_joint_dataset,
    load_eeg,
    load_features,
    make_split,
    mask_time_window,
    select_channels,
)


class DataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        train = np.zeros((20, 4, 63, 250), dtype=np.float32)
        test = np.zeros((4, 80, 63, 250), dtype=np.float32)
        for concept in range(2):
            for image in range(10):
                train[concept * 10 + image] = concept + image / 10.0
        np.save(
            self.root / "train.npy",
            {"preprocessed_eeg_data": train, "times": np.arange(250), "ch_names": [str(i) for i in range(63)]},
            allow_pickle=True,
        )
        np.save(
            self.root / "test.npy",
            {"preprocessed_eeg_data": test, "times": np.arange(250), "ch_names": [str(i) for i in range(63)]},
            allow_pickle=True,
        )
        torch.save(
            {
                "img_features": torch.arange(20, dtype=torch.float32).reshape(20, 1).repeat(1, 1024),
                "text_features": torch.arange(2, dtype=torch.float32).reshape(2, 1).repeat(1, 1024),
            },
            self.root / "train_features.pt",
        )
        torch.save(
            {"img_features": torch.ones(4, 1024), "text_features": torch.ones(4, 1024)},
            self.root / "test_features.pt",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_shared_split_is_identical_across_subjects(self):
        splits = [
            make_split(1654, 200, seed=20261205, subject=f"sub-{i:02d}", shared=True)
            for i in range(1, 11)
        ]
        for item in splits[1:]:
            self.assertTrue(np.array_equal(item.val_concepts, splits[0].val_concepts))
            self.assertTrue(np.array_equal(item.train_concepts, splits[0].train_concepts))
        self.assertFalse(
            set(splits[0].train_concepts.tolist())
            & set(splits[0].val_concepts.tolist())
        )

    def test_shapes_and_split(self):
        train, _, channels = load_eeg(self.root / "train.npy")
        test, _, _ = load_eeg(self.root / "test.npy")
        self.assertEqual(train.shape, (20, 4, 63, 250))
        self.assertEqual(test.shape, (4, 80, 63, 250))
        self.assertEqual(len(channels), 63)

        image_features, text_features = load_features(self.root / "train_features.pt")
        split = make_split(2, 1, seed=7, subject="sub-01")
        self.assertEqual(len(split.train_concepts) + len(split.val_concepts), 2)
        splits = [make_split(20, 4, seed=20261205, subject=f"sub-{i:02d}", shared=True) for i in range(1, 11)]
        for item in splits[1:]:
            self.assertTrue(np.array_equal(item.val_concepts, splits[0].val_concepts))
            self.assertTrue(np.array_equal(item.train_concepts, splits[0].train_concepts))
        self.assertFalse(set(splits[0].train_concepts.tolist()) & set(splits[0].val_concepts.tolist()))

        dataset = build_training_dataset(train, image_features, text_features, np.array([0, 1]))
        self.assertEqual(len(dataset), 80)
        eeg, image, text, image_id = dataset[0]
        self.assertEqual(tuple(eeg.shape), (63, 250))
        self.assertEqual(tuple(image.shape), (1024,))
        self.assertEqual(tuple(text.shape), (1024,))
        self.assertTrue(torch.equal(dataset[0][0], torch.from_numpy(train[0, 0])))
        self.assertTrue(torch.equal(dataset[4][0], torch.from_numpy(train[1, 0])))
        self.assertTrue(torch.equal(dataset[40][0], torch.from_numpy(train[10, 0])))

        val_eeg, val_gallery, val_labels = build_validation(
            train, image_features, np.array([0]), gallery_image=0, query_images=[0]
        )
        self.assertEqual(tuple(val_eeg.shape), (1, 63, 250))
        self.assertEqual(tuple(val_gallery.shape), (1, 1024))
        self.assertEqual(val_labels.tolist(), [0])
        self.assertTrue(torch.equal(val_eeg[0], torch.from_numpy(train[0].mean(axis=0))))
        self.assertTrue(torch.equal(val_gallery[0], image_features[0]))

        joint = build_joint_dataset(
            [torch.from_numpy(train).half(), torch.from_numpy(train).half()],
            image_features,
            text_features,
            np.array([0, 1]),
            seed=1,
        )
        self.assertEqual(len(joint), 40)
        self.assertEqual(len(joint[0]), 5)
        self.assertEqual(joint[0][4], 0)
        sampler = JointBatchSampler(n_images=20, batch_size=4, n_subjects=2, repeats=1, seed=1)
        for batch in sampler:
            positions = [index % 20 for index in batch]
            self.assertEqual(len(positions), len(set(positions)))
            self.assertTrue(all(0 <= index < 40 for index in batch))

        image_dataset = build_image_dataset(
            train, image_features, text_features, np.array([0]), seed=1
        )
        self.assertEqual(len(image_dataset), 10)
        self.assertEqual(len(image_dataset[0]), 4)
        sampler = ImageBatchSampler(
            np.arange(10), np.array([0]), batch_size=2, mode="unique_image", seed=1
        )
        batches = list(sampler)
        self.assertTrue(all(len(batch) == 2 for batch in batches))

        folds = build_validation_folds(train, image_features, np.array([0]), n_folds=10)
        self.assertEqual(len(folds), 10)
        for fold in folds:
            self.assertEqual(tuple(fold[0].shape), (1, 63, 250))
            self.assertEqual(tuple(fold[1].shape), (1, 1024))
            self.assertEqual(fold[2].tolist(), [0])
        self.assertTrue(torch.equal(folds[0][0], val_eeg))
        self.assertTrue(torch.equal(folds[0][1], val_gallery))

        test_eeg, test_gallery, test_labels = build_test(test, image_features[:4])
        self.assertEqual(tuple(test_eeg.shape), (4, 63, 250))
        self.assertEqual(tuple(test_gallery.shape), (4, 1024))
        self.assertEqual(test_labels.tolist(), [0, 1, 2, 3])

        subset, subset_names = select_channels(train, [str(i) for i in range(63)], ["0", "2", "4"])
        self.assertEqual(subset.shape[2], 3)
        self.assertEqual(subset_names, ["0", "2", "4"])

        times = np.arange(250, dtype=np.float32) / 250.0
        windowed = mask_time_window(np.ones((1, 1, 1, 250), dtype=np.float32), times, [0.1, 0.2])
        self.assertTrue(np.all(windowed[..., :25] == 0))
        self.assertTrue(np.all(windowed[..., 25:51] == 1))
        self.assertTrue(np.all(windowed[..., 51:] == 0))

        averaged = build_training_dataset(
            train,
            image_features,
            text_features,
            np.array([0, 1]),
            repetition_mode="average_random",
            seed=3,
        )
        avg_eeg, _, _, _ = averaged[0]
        self.assertEqual(tuple(avg_eeg.shape), (63, 250))
        self.assertTrue(torch.isfinite(avg_eeg).all())


if __name__ == "__main__":
    unittest.main()
