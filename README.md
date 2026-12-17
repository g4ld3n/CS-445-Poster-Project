# CS-445-Poster-Project
_Does changing the size of the validation dataset used for gradient-optimized temperature scaling affect a CNN’s confidence calibration on CIFAR-10, as measured by test-set Expected Calibration Error (ECE)?_

## Description
Neural networks often make accurate predictions, but as we learned, their confidence in those predictions does not always reflect the actual accuracy. For example, a model could predict that something belongs to a particular class with a 90% confidence, despite the fact that predictions at that confidence level are only correct about 70% of the time. One technique that is used to address this issue is temperature scaling, which adjusts a model’s predictions without modifying its actual accuracy. This project will investigate how the amount of validation data used for temperature scaling affects the confidence calibration of a Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset.

This experiment will involve training a CNN on CIFAR-10 and applying temperature scaling using validation datasets of different sizes (i.e. 100, 200, 500, 1000, 5000). Gradient descent will be used to determine the optimal temperature for each dataset size. Resulting models will be evaluated on a separate testing set using Expected Calibration Error (ECE). The goal is to determine how much calibration data is necessary to produce reliable confidence estimates and whether using additional data continues to improve calibration.

### AI Usage
Used ChatGPT to generate code and find sources for the annotated bibliography, as well as create the visual design for the poster.

## How to Run the Code

### Setup
conda create -n golden445 python=3.11 -y
conda activate golden445
python -m pip install -r requirements.txt
python dataset.py

### How to Run
Navigate to the folder where dataset.py is located, then run python dataset.py.
For the full experiment run:
python experiment.py --epochs 20 --calibration-sizes 100 200 500 1000 5000 --repeats 5 --seed 42 --output-dir results_repro