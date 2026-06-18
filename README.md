
This report demonstrated the application of Multilayer Perceptron networks to both classification and
regression problems. For the Iris classification task, the MLP achieved 96.67% accuracy with a compact
two-hidden-layer network (64→32), converging in 305 epochs. The near-perfect performance on setosa
and strong performance on versicolor/virginica confirms MLP's effectiveness even on small datasets after
standardisation.
For the Diabetes regression task, a deeper network (128→64→32) was used to capture the more
complex non-linear relationships in the medical features. The R² of 0.436 reflects the inherent difficulty of
predicting biological outcomes from baseline measurements. Practical improvements could include feature
engineering, dropout regularisation, or ensemble methods.
The key distinction between the two tasks lies in the output layer activation and loss function: Softmax
+ Cross-Entropy for classification, and Linear activation + MSE for regression. Both rely on the same core
MLP architecture, backpropagation, and Adam optimiser

## Tech Stack
- Python

## How to Run
python classification_regression_mlp.py

## Author
Meshack Otieno | https://github.com/Meshackoo
EOF
