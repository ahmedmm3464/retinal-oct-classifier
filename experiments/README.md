# Experimentation

The runner supports the majority baseline, logistic regression, MLP,
SimpleCNN, frozen ResNet50, and fine-tuned ResNet50. It uses
`configs/experiments.yaml` for the shared reference and model-specific
settings, then performs one-factor-at-a-time studies for learning rate,
batch size, optimizer, and the selected model's architecture factor. Each run
logs its ID, date, author, hyperparameters, seed, training time, parameter
count, training/validation metrics, and learning-curve image to
`experiments/experiment_log.csv` and `experiments/plots/`.
Model-specific sweep candidates can be set under `model_sweeps`; ResNet50
uses batch sizes 4, 8, and 16 to fit within limited GPU memory.
Learning-curve plots include the model, study factor, seed, all logged
hyperparameters, and run configuration in a wrapped, expanded title so settings
such as the optimizer remain visible.

Preview a study without training:

    python -m experiments.runner --model logistic_regression --study architecture --dry-run

Run a selected model's individual study:

    python -m experiments.runner --model mlp --study optimizer

After selecting batch size 16, compare optimizer choices with the other
reference settings held fixed:

    python -m experiments.runner --model simple_cnn --study optimizer --reference-batch-size 16

Run one reference evaluation for every project model:

    python -m experiments.runner --model all --study reference

`--model all` is intentionally limited to reference runs. The majority
baseline also supports only `--study reference`.

Run all one-factor studies for a trainable model, select each factor using
validation macro-F1, and run the selected configuration with three seeds:

    python -m experiments.runner --model simple_cnn --study all

Resume an interrupted all-study from its completed run log. Matching completed
candidates are reused, so in-progress candidates are retrained from epoch 1:

    python -m experiments.runner --model simple_cnn --study all --resume

The runner does not evaluate on the test set. Use the held-out test set only
after selecting the final configuration.

## Run on a Colab GPU

Clone this repository in Colab, mount Google Drive, and make the dataset folder
available in Drive with the same `train`, `val`, and `test` layout expected by
`data/splits.csv`. Then run from the repository root in a notebook cell:

    !python -m experiments.runner --model simple_cnn --study all --environment colab --image-dir "/content/drive/MyDrive/OCT2017" --splits-csv "data/splits.csv" --require-gpu

Change `--image-dir` to the mounted folder containing the dataset. The runner
checks that TensorFlow sees a GPU before starting when `--require-gpu` is set.
To run the optimizer comparison on Colab using the selected batch size:

    !python -m experiments.runner --model simple_cnn --study optimizer --reference-batch-size 16 --environment colab --image-dir "/content/drive/MyDrive/OCT2017" --splits-csv "data/splits.csv" --require-gpu
