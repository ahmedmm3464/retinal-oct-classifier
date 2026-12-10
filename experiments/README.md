# Experimentation

The runner uses `configs/experiments.yaml` as a fixed reference configuration
and performs one-factor-at-a-time studies for learning rate, batch size,
optimizer, and CNN filter widths. Each run logs its ID, date, author,
hyperparameters, seed, training time, parameter count, training/validation
metrics, and learning-curve image to `experiments/experiment_log.csv` and
`experiments/plots/`.

Preview a study without training:

    py experiments/experiments --study learning-rate --dry-run

Run an individual study:

    py experiments/experiments --study optimizer

Run all four studies, select each factor using validation macro-F1, and run
the selected configuration with three seeds:

    py experiments/experiments --study all

The runner does not evaluate on the test set. Use the held-out test set only
after selecting the final configuration.

## Run on a Colab GPU

Clone this repository in Colab, mount Google Drive, and make the dataset folder
available in Drive with the same `train`, `val`, and `test` layout expected by
`data/splits.csv`. Then run from the repository root in a notebook cell:

    !python experiments/experiments --study all --environment colab --image-dir "/content/drive/MyDrive/OCT2017" --splits-csv "data/splits.csv" --require-gpu

Change `--image-dir` to the mounted folder containing the dataset. The runner
checks that TensorFlow sees a GPU before starting when `--require-gpu` is set.
