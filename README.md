# Classifying Tiny Images with a Convolutional Neural Network

**CSC 632 Final Project**

## Project overview

My project trains a computer model to recognize ten types of animals and vehicles in CIFAR-10 images. I used Python and TensorFlow to build a small convolutional neural network (CNN) and tried different training settings to improve its accuracy. I used TensorBoard to show how the model learned and how well it recognized validation images it had not trained on.

## Dataset

[CIFAR-10](https://www.tensorflow.org/datasets/catalog/cifar10) contains 60,000 color images, each 32 x 32 pixels, in these categories:

**Airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.**

| Purpose | Images |
|---|---:|
| Training: learn model weights | 45,000 |
| Validation: compare training settings | 5,000 |
| Test: assess the final model | 10,000 |

Keras reserves 10% of the original 50,000 training images using `validation_split=0.1`. Pixel values are scaled from 0-255 to 0-1. The results below are **validation results**; the documented notebook does not include a final test-set evaluation.

## Tools and model

- Python with TensorFlow/Keras and NumPy
- Google Colab for execution
- TensorBoard for training and validation charts
- Google Drive for datasets, checkpoints, and logs
- GitHub for notebook version history

The CNN uses two convolution layers with 32 and 64 filters, each followed by max pooling. A 128-unit dense layer, dropout of 0.3, and a ten-unit output layer complete the model. It has **545,098 trainable parameters**.

Training uses Adam, batch size 128, and sparse categorical cross-entropy with `from_logits=True`. The output layer returns raw class scores rather than applying softmax.

## Project files

The code and notebook results are saved in GitHub, while the dataset, trained models, and TensorBoard logs are saved in Google Drive.

[Open the shared Google Drive project folder](https://drive.google.com/drive/folders/1vq4q_QYoYB5CzG_1mrs9ECAgnLCzAsJY?usp=drive_link)

The folder is shared as **Anyone with the link — Viewer**. I checked that it could be opened without signing in. It contains `cifar10.npz`, model checkpoints, CSV histories, and TensorBoard event files. The results below use the December 2 baseline and augmentation run folders; newer runs may also be present.

To use these files in your own Colab session, download and copy the files into your own Drive under `MyDrive/CIFAR10_Project`, preserving the folder structure, or adjust the notebook paths to your local copies. Opening a shared folder does not automatically mount it in Colab.

## How to run

### 1. Open the notebook

[Open in Google Colab](https://colab.research.google.com/github/USM-rbjjoy1/CSC-632-Final-Project/blob/main/CSC_632_Final_Project_Brent_Joy.ipynb)

Save your own copy. A GPU is recommended for faster training, but the code also runs on a CPU. Colab GPU availability and free-tier usage limits vary.

### 2. Connect Google Drive

Run the notebook's Drive connection cell and authorize access:

```python
from google.colab import drive

drive.mount("/content/drive")
```

### 3. Prepare your own dataset file

**The dataset and model files are not stored in this repository.** You can download them from the shared Google Drive project folder above. The notebook expects `MyDrive/CIFAR10_Project/cifar10.npz` to exist in your own mounted Drive.

For your first run, add this setup cell after connecting Drive and before the notebook's data-loading cell:

```python
from pathlib import Path
import numpy as np
import tensorflow as tf

project_dir = Path("/content/drive/MyDrive/CIFAR10_Project")
project_dir.mkdir(parents=True, exist_ok=True)
dataset_path = project_dir / "cifar10.npz"

if not dataset_path.exists():
    (train_images, train_labels), (test_images, test_labels) = (
        tf.keras.datasets.cifar10.load_data()
    )
    np.savez_compressed(
        dataset_path,
        x_train=train_images,
        y_train=train_labels,
        x_test=test_images,
        y_test=test_labels,
    )

print("Dataset file:", dataset_path)
```

This downloads CIFAR-10 automatically if it is not already in the runtime's Keras cache. It saves the original 8-bit images to Drive; the notebook's loader normalizes them afterward. Future runtimes can reuse the Drive file without downloading the dataset again.

### 4. Run the experiments

Run code cells individually in notebook order. Allow each training call to finish before continuing.

- Experiments 1-3 train the original CNN through epochs 1-20.
- Experiments 4-5 train a separate CNN with augmentation through epochs 1-20.
- Rerunning a model-building cell resets that model's weights.
- Continuation cells use `initial_epoch` and a final epoch total to preserve correct numbering.
- Guards check the expected epoch count to help prevent accidental repeated training.

The recovery cell is optional for an uninterrupted run: it does nothing when `model` already exists. After a runtime restart, its hard-coded baseline folder must be changed to **your own saved run** before restoring `epoch_10.keras`. It restores that specific checkpoint, not whichever checkpoint is newest.

### 5. Open both TensorBoard views

After training, update the `baseline_logs` and `augmentation_logs` paths in the final viewer cells to match the run folders printed during **your** training. To view my recorded runs without retraining, copy their logs from the shared project folder into the matching locations in your own Drive, or adjust the viewer paths to your copies.

Run each viewer cell to display its model's saved logs. Select **Scalars** and both `train` and `validation`. Epoch-chart step 0 means epoch 1, and step 19 means epoch 20. Use raw values, or set smoothing to zero, when reporting exact results.

Opening TensorBoard does not retrain a model. Its live dashboards require a connected Colab runtime and access to the event files; they are not interactive inside GitHub.

## Experiments

I organized the project into **five training stages and two separately initialized models**, not five independent models.

| Experiment | Model | Epochs in this stage | Change and purpose |
|---|---|---|---|
| 1 | Original CNN | 1-10 | Establish a baseline with dropout 0.3 and learning rate 0.001. |
| 2 | Same original CNN | 11-15 | Add five epochs to check whether more training improves validation accuracy. |
| 3 | Same original CNN | 16-20 | Lower learning rate to 0.0001 for smaller updates while training five more epochs. |
| 4 | Fresh augmentation CNN | 1-10 | Add random horizontal flips and translations of up to 10%; use dropout 0.3 and learning rate 0.001. |
| 5 | Same augmentation CNN | 11-20 | Add ten epochs while keeping learning rate 0.001 and all other settings unchanged. |

Augmentation is active during training only. Validation images are not randomly transformed, and dropout is disabled during validation.

## Results

These figures come from the saved outputs in [commit `0cdd214`](https://github.com/USM-rbjjoy1/CSC-632-Final-Project/commit/0cdd2143ab628db6fdb787aeb5cf6c9c2ffc2dbd). They report the **last epoch of each stage**, not an automatically selected best checkpoint.

| Experiment | Total epochs | Training accuracy | Validation accuracy | Validation loss |
|---|---:|---:|---:|---:|
| 1 | 10 | 74.49% | 71.54% | 0.8468 |
| 2 | 15 | 80.08% | 73.64% | 0.8197 |
| 3 | 20 | 85.41% | 75.36% | 0.8065 |
| 4 | 10 | 64.62% | 69.02% | 0.9014 |
| 5 | 20 | 69.22% | 74.58% | 0.7327 |

The original CNN finished with slightly higher validation accuracy, while the augmentation CNN finished with lower validation loss. Augmentation makes the training task harder, so its lower training accuracy is not directly comparable to training accuracy without augmentation.

I used different learning-rate schedules for the final models. These single runs do **not** establish that either approach is universally better.

## TensorBoard charts

| Chart | Meaning |
|---|---|
| `epoch_accuracy` | Training and validation accuracy by epoch; higher is better. |
| `epoch_loss` | Training and validation cross-entropy by epoch; lower is better. |
| `epoch_learning_rate` | The optimizer's learning-rate setting during training. |
| `evaluation_accuracy_vs_iterations` | Validation accuracy against cumulative optimizer updates. |
| `evaluation_loss_vs_iterations` | Validation loss against cumulative optimizer updates. |

The `evaluation_*` charts are produced by validation during training; they are not separate test-set results. With 45,000 training images and batch size 128, there are 352 batches per epoch and 7,040 optimizer updates over 20 epochs.

Weight histograms were not recorded because `histogram_freq` was left at its default of zero.

## Saved files

Files are stored in your own Google Drive:

```text
MyDrive/CIFAR10_Project/
  cifar10.npz
  runs/
    baseline_<timestamp>/
      epoch_01.keras ... epoch_20.keras
      history.csv
      logs/
        train/
        validation/
    augmentation_<timestamp>/
      epoch_01.keras ... epoch_20.keras
      history.csv
      logs/
        train/
        validation/
```

Each complete `.keras` model includes its architecture, learned weights, and optimizer state. Every epoch is saved; the notebook does not automatically choose and restore the best checkpoint. Epoch numbers in filenames are one-based; CSV epoch indices are zero-based.

GitHub commits preserve the notebook's code and saved cell outputs. They do not include the Drive dataset, model checkpoints, or TensorBoard event files. Keep those files in Drive to recover after a Colab runtime is deleted.

## Key takeaways

1. A CNN learns patterns in images to recognize different objects.
2. Training images teach the model, validation images guide training choices, and test images check its final performance.
3. Epochs control how many times the model learns from the training set, while the learning rate controls how much its weights change.
4. Data augmentation and dropout make training harder, so validation accuracy can sometimes be higher than training accuracy.
5. Accuracy and loss tell different parts of the story, and experiments need similar settings for a fair comparison.

## Limitations and next steps

- Each model family was run once; repeated runs are needed to assess consistency.
- The two families did not have explicitly matched initial CNN weights.
- Their learning-rate schedules differed after epoch 15.
- A fixed seed and saved optimizer state do not guarantee identical results across runtime restarts, hardware, or software versions.
- Training and validation metrics for the augmented model are measured under different conditions; their gap alone does not prove overfitting was eliminated.
- Final test-set performance has not been reported in the documented commit.

My next steps are to freeze the chosen training protocol, evaluate the final model on the held-out test set, and compare methods with matched schedules and repeated seeds.

## Interesting bit of Info

I was able to write the code in 2 days. I didn't need weeks of commits. How you ask? It benefits you greatly to take CSC 632 Artificial Intelligence, CSC 606 Machine Learning, and CSC 648 Deep Learning in the same semester. The concepts AND assignments overlap greatly. This is probably my 7th CNN assignment this semester between the 3 courses, IFKYK.

## References

- [CIFAR-10 dataset](https://www.tensorflow.org/datasets/catalog/cifar10)
- [Keras model training APIs](https://keras.io/api/models/model_training_apis/)
- [TensorBoard callback documentation](https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/TensorBoard)
- [Keras model saving and serialization](https://keras.io/guides/serialization_and_saving/)
- [ACM Report Inspiration](https://dl.acm.org/doi/epdf/10.1145/3582197.3582216)
