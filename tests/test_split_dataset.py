import os
import tempfile

from paddlex.modules.image_classification.dataset_checker.dataset_src.split_dataset import (
    split_dataset,
)


def test_split_dataset_keeps_entries_on_separate_lines():
    with tempfile.TemporaryDirectory() as root:
        # The last line of train.txt has no trailing newline.
        with open(os.path.join(root, "train.txt"), "w") as f:
            f.write("a.jpg 0\nb.jpg 1")
        with open(os.path.join(root, "val.txt"), "w") as f:
            f.write("c.jpg 0\nd.jpg 1\n")
        split_dataset(root, 50, 50)
        entries = []
        for name in ("train.txt", "val.txt"):
            with open(os.path.join(root, name)) as f:
                entries.extend(line.strip() for line in f if line.strip())
        assert sorted(entries) == ["a.jpg 0", "b.jpg 1", "c.jpg 0", "d.jpg 1"]


if __name__ == "__main__":
    test_split_dataset_keeps_entries_on_separate_lines()
