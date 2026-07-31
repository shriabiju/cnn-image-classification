# AI-ML Assignment 9 — Image Classification using Convolutional Neural Networks (CNN)

## Objective
An animal welfare organization wants to automate the classification of pet images
into Cats and Dogs. This project develops a Convolutional Neural Network (CNN) model
to classify images accurately.

## Dataset Link
Cats vs Dogs Classification dataset (Kaggle):
https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset

> The dataset is **not** included in this repo — download it from the Kaggle link
> above, extract it, and place it in the project folder (or point the `DATASET_DIR`
> variable at the top of the notebook to wherever you extracted it). It should
> contain one subfolder per class (e.g. `Cat/`, `Dog/`) directly under `DATASET_DIR`.

## Libraries Used
- numpy
- matplotlib
- tensorflow / keras (image_dataset_from_directory, Sequential, Conv2D, MaxPooling2D,
  Flatten, Dense)
- scikit-learn (precision_score, recall_score, f1_score, confusion_matrix,
  classification_report)

## Methodology
1. **Data Understanding** — Loaded the dataset directly from its folder structure,
   printed that folder structure, displayed five sample images with their class
   labels, and identified the number of classes, image dimensions, and total image
   count.
2. **Data Preprocessing** — Resized all images to 128×128 pixels and normalized pixel
   values to the 0–1 range, split the dataset into 80% training / 20% testing using
   `image_dataset_from_directory`'s `validation_split`, and built an efficient
   `tf.data` input pipeline (cache + shuffle + prefetch) as the data generator.
3. **Model Development** — Built a CNN with three Conv2D + MaxPooling2D blocks
   (32 → 64 → 128 filters, ReLU activations), a Flatten layer, a 128-neuron Dense
   layer, and a single sigmoid output neuron for binary classification. Compiled with
   the Adam optimizer and binary crossentropy loss, and trained for 10 epochs.
4. **Model Evaluation** — Evaluated test accuracy, precision, recall, and F1-score,
   plotted a confusion matrix and printed a classification report, and plotted
   accuracy vs. epoch and loss vs. epoch curves.

## CNN Architecture
| Layer | Type | Filters/Units | Kernel/Pool | Activation |
|---|---|---|---|---|
| Input | — | 128×128×3 | — | — |
| Conv Block 1 | Conv2D + MaxPooling2D | 32 | 3×3 / 2×2 | ReLU |
| Conv Block 2 | Conv2D + MaxPooling2D | 64 | 3×3 / 2×2 | ReLU |
| Conv Block 3 | Conv2D + MaxPooling2D | 128 | 3×3 / 2×2 | ReLU |
| Flatten | — | — | — | — |
| Dense | Dense | 128 | — | ReLU |
| Output | Dense | 1 | — | Sigmoid |

**Compile settings:** Optimizer = Adam, Loss = Binary Crossentropy, Metric = Accuracy
**Training:** 10 epochs

## Results
See `Assignment-9.ipynb` for exact metric values from your run — results depend on the
downloaded dataset. In general, this architecture is expected to reach 80–90%+ test
accuracy on a clean cats-vs-dogs dataset after 10 epochs, with most misclassifications
coming from ambiguous, low-quality, or partially visible pet images.

## Conclusion
This project built a Convolutional Neural Network to classify pet images as cats or
dogs, using three convolution-and-pooling blocks (32, 64, and 128 filters) followed by
a dense classification head with a sigmoid output. After resizing all images to
128×128 pixels, normalizing pixel values to the 0–1 range, and splitting the data
80/20, the model was trained for 10 epochs with the Adam optimizer and binary
crossentropy loss. Convolution and pooling layers are the core of what makes a CNN
effective for images: convolutional filters slide across the image learning to detect
local visual patterns such as edges, textures, and shapes, while pooling layers
progressively shrink the spatial dimensions and make those learned features more
robust to small shifts or distortions in where an object appears in the frame. This
gives CNNs a clear advantage over a plain ANN for image classification: a fully
connected ANN treats every pixel as an independent input and has no notion of spatial
locality, so it cannot efficiently learn that neighboring pixels are related, whereas
a CNN's convolutional filters exploit that spatial structure directly, requiring far
fewer parameters to learn meaningful visual features. One limitation of CNNs is that
they typically require large amounts of labeled training data and considerable
computation to train well; with too few images, or too few epochs, a CNN can overfit
or fail to learn generalizable features, and training deep CNN architectures is also
significantly more computationally expensive than simpler models.
