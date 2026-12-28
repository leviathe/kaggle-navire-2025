# Ship recognition

Sorts small pictures of ships into 13 types, from destroyers to very small fishing boats. Made for a Kaggle competition with 120 teams, as the final project of an introduction to neural networks at EPITA.

## Result

| On the validation set | |
| --- | --- |
| Accuracy | 79% |
| Weakest type | very small fishing boats (`vsmallfish`), F1 score of 45% |

The model mostly mixes up very small and small fishing boats. It also hesitates a little on destroyers.

## Model

A convolutional network designed for this project and trained from scratch, inspired by VGG16 and ResNet. It takes 32 × 32 colour images.

| Block | Layers |
| --- | --- |
| 1 | 2 convolutions, 32 filters |
| 2 | 3 convolutions, 64 filters |
| 3 | 3 convolutions, 128 filters |
| Output | global average pooling, 256 units, softmax over 13 types |

Every convolution is followed by batch normalisation. Every block ends with max pooling and dropout, from 25% to 40%, then 50% before the output.

## Training

- **Rare types count more.** Some types have far fewer images, so class weights balance their share of the loss.
- **Light augmentation.** Shifts of up to 10% and horizontal flips, on the training images only.
- **Split.** 80% for training, 20% for validation.
- **Up to 80 epochs** with Adam, stopped early after 20 without progress.

## Run it

The notebook is written for Kaggle and expects the competition data in `/kaggle/input/navires-2025/`. The data is not in this repository.

1. Open `notebook.ipynb` in a Kaggle notebook and attach the competition data.
2. Run every cell. It trains the model, prints the scores and writes the predictions to `reco_nav.csv`.

The comments in the notebook are in French.

## What I would try next

More images of the small fishing boats, or a stronger architecture: the validation loss stops following the training loss, which suggests this model has reached its limit on this data.

Built with TensorFlow and Keras. Paul Pazart, 2025.
