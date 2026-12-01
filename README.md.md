# Micrograd Learning Lab

### Understanding how neural networks learn — one mathematical operation at a time

**Micrograd Learning Lab** is a hands-on Python and Jupyter Notebook project for understanding the fundamentals behind automatic differentiation, backpropagation, and neural-network training.

Instead of treating a neural network as a black box, this project works through the mathematics and the code step by step. It starts with simple functions and derivatives, builds a small scalar-based automatic differentiation engine, visualizes how values and gradients flow through a computation graph, and then uses that engine to construct and train a small multi-layer perceptron (MLP).

The project is based on the ideas and implementation approach introduced in [Micrograd by Andrej Karpathy](https://github.com/karpathy/micrograd). The notebooks organize the material as a guided learning experience, with explanations, worked examples, visualizations, and a small end-to-end training exercise.

> **Who is this for?** Beginners and intermediate learners who know basic Python and want to understand what happens inside the training process of a neural network—not just how to call a machine-learning library.

---

## Why this project exists

Machine-learning libraries make it possible to build and train neural networks with only a few lines of code. That convenience is powerful, but it can hide the mathematics and sequence of operations happening underneath.

This project makes those steps visible.

You will see how a number becomes part of a computation graph, how a derivative measures the effect of changing that number, how the chain rule passes gradients backward through connected operations, and how those gradients are eventually used to update the parameters of a neural network.

The goal is not to build a large or production-ready AI system. The goal is to develop a strong mental model of the mechanisms that make neural networks learn.

## What you will build

By the end of the notebooks, you will have worked through a miniature neural-network training system with these components:

1. **A scalar value engine** — a `Value` object that stores a numerical value, its gradient, and the operations that produced it.
2. **A computation graph** — a directed graph showing how input values combine to produce an output.
3. **A backpropagation mechanism** — a reverse pass that applies the chain rule to calculate gradients throughout the graph.
4. **A neuron** — a unit that combines inputs with weights and a bias, then applies an activation function.
5. **A layer and an MLP** — groups of neurons connected to form a small feed-forward neural network.
6. **A training loop** — a repeated process of making predictions, measuring error, calculating gradients, and updating parameters with gradient descent.

The implementation is intentionally small so that the important logic can be inspected and understood.

---

## Learning outcomes

After completing the project, you should be able to explain the following ideas in your own words and identify where they appear in the code.

| Topic | What you will understand |
|---|---|
| Functions and derivatives | How an input maps to an output, what a slope represents, and what a derivative tells us about a function. |
| Finite differences | How to estimate a derivative by making a very small change to an input. |
| Partial derivatives | How to measure the effect of changing one variable while keeping the other variables fixed. |
| The `Value` object | Why a value needs to store more than its numerical data when gradients must be calculated later. |
| Computation graphs | How mathematical operations form a directed graph of dependencies. |
| The chain rule | How the effect of an earlier value on the final output is calculated through intermediate operations. |
| Reverse-mode automatic differentiation | How a backward pass efficiently calculates gradients for all values that contributed to one scalar output. |
| Gradient accumulation | Why gradients must be added when the same value contributes to an expression through more than one path. |
| Gradient checking | How to compare an automatically calculated gradient with a numerical finite-difference estimate. |
| Neurons and activation functions | How weights, bias, weighted sums, and `tanh` turn inputs into a neuron's output. |
| Layers and MLPs | How individual neurons are grouped and connected to form a neural network. |
| Loss and optimization | How prediction error is measured and how gradient descent changes model parameters to reduce it. |

## How the learning process fits together

The central idea can be understood as a loop:

```text
Input data
   │
   ▼
Forward pass
   │  The network makes a prediction using its weights and biases.
   ▼
Loss calculation
   │  The loss measures how far the prediction is from the target.
   ▼
Backpropagation
   │  The chain rule calculates how each parameter contributed to the loss.
   ▼
Gradient descent
   │  The parameters are adjusted using their gradients.
   └──────────────────────► Repeat
```

In simple terms:

- **Weights** determine how strongly inputs influence a neuron.
- **Biases** shift the neuron's weighted sum.
- **Predictions** are the outputs produced by the network.
- **Loss** measures the model's prediction error.
- **Gradients** indicate how changing a value or parameter changes the loss.
- **Gradient descent** uses those gradients to update the parameters in an attempt to reduce the loss.

Training repeats this process over many steps. The network is not given the correct weights directly; it gradually adjusts them based on the error signal.

---

## Notebook guide

The notebooks are intended to be completed in order. The suggested filenames below make the learning sequence clear in the GitHub repository; rename your uploaded notebook files to match these names, or update the links if you prefer different filenames.

### Part 1 — Mathematical foundations and the autograd engine

**Suggested file:** [`notebooks/01_autograd_and_backpropagation.ipynb`](notebooks/01_autograd_and_backpropagation.ipynb)

This part builds the mathematical foundation before introducing the neural network.

You will work through:

1. Functions, outputs, and derivatives.
2. Estimating derivatives with finite differences.
3. Partial derivatives using expressions with multiple variables.
4. Creating the scalar `Value` object.
5. Tracking the operations and parent values that form a computation graph.
6. Implementing local backward rules for mathematical operations.
7. Applying the chain rule through the graph.
8. Traversing the graph in reverse order to calculate gradients.
9. Visualizing the computation graph with Graphviz.
10. Checking automatic gradients against numerical estimates.
11. Understanding why gradient contributions must accumulate when a value is reused.

**Main takeaway:** You understand how a scalar output can carry information backward through the operations that created it, allowing the derivative of the output with respect to earlier values to be calculated automatically.

### Part 2 — Neurons, neural networks, and training

**Suggested file:** [`notebooks/02_neurons_mlp_and_training.ipynb`](notebooks/02_neurons_mlp_and_training.ipynb)

Once the automatic differentiation engine is understood, this part uses it to build and train a neural network.

You will work through:

1. A neuron's weighted sum and bias.
2. The `tanh` activation function and its derivative.
3. Backpropagation through a neuron.
4. Building a `Neuron` class.
5. Grouping neurons into a `Layer`.
6. Connecting layers to create a multi-layer perceptron (MLP).
7. Collecting the network's trainable parameters.
8. Performing a forward pass to generate predictions.
9. Calculating a loss from predictions and target values.
10. Resetting gradients, running backpropagation, and updating parameters.
11. Observing the loss curve and the network's predictions after training.

The training example is deliberately small: it uses four examples, each with three numerical input features and a target of either `+1` or `-1`. The notebook builds an `MLP(3, [4, 4, 1])` and trains it with a squared-error loss and gradient descent.

**Main takeaway:** You see how the same `Value` and backward-pass mechanism can be combined into neurons and layers, then used to train a neural network end to end.

---

## Requirements

- Python 3
- Jupyter Notebook
- NumPy
- Matplotlib
- The Python `graphviz` package
- The Graphviz application (the separate system program that renders graph diagrams)

**Optional:** PyTorch is used only in an optional gradient-comparison exercise, if you choose to run it. It is not required for the core notebook implementation or the training example.

You do **not** need to install the `micrograd` package from PyPI to run the guided notebook implementation described here; the notebook builds the educational components directly.

---

## Installation and setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Replace the URL with the address of your GitHub repository.

### 2. Create a virtual environment

A virtual environment keeps this project's Python packages separate from other Python projects.

**Windows — PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation in the current terminal, run this once in that terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the Python dependencies

With the virtual environment activated, run:

```bash
python -m pip install --upgrade pip
python -m pip install numpy matplotlib graphviz ipykernel notebook
```

### 4. Install Graphviz itself

The Python package and the Graphviz application are two separate requirements. The Python package creates graph descriptions; the Graphviz application provides the `dot` executable that renders them.

**Windows — Windows Package Manager**

```powershell
winget install -e --id Graphviz.Graphviz
```

After installation, open a new terminal so the updated `PATH` can be detected.

**macOS — Homebrew**

```bash
brew install graphviz
```

**Ubuntu / Debian**

```bash
sudo apt-get update
sudo apt-get install graphviz
```

Verify that Graphviz is available:

```bash
dot -V
```

The command should print the installed Graphviz version. If it is not recognized, add the directory containing `dot` to your system `PATH`, then restart your terminal and Jupyter Notebook.

### 5. Register the environment as a Jupyter kernel

```bash
python -m ipykernel install --user --name micrograd-learning --display-name "Python (Micrograd Learning Lab)"
```

This makes the virtual environment selectable from Jupyter's kernel menu.

### 6. Start Jupyter Notebook

Run this command from the repository's root directory:

```bash
jupyter notebook
```

In the browser window that opens:

1. Open the Part 1 notebook.
2. Select the **Python (Micrograd Learning Lab)** kernel.
3. Run the cells from top to bottom, in order.
4. Complete Part 1 before moving to Part 2.

> **Important:** If you change a class definition or rerun cells out of order, restart the kernel and run the notebook from the beginning. This avoids stale variables and inconsistent gradient values.

---

## Recommended repository structure

A clean structure for publishing the project is:

```text
micrograd-learning-lab/
│
├── README.md
├── LICENSE
├── requirements.txt
│
└── notebooks/
    ├── 01_autograd_and_backpropagation.ipynb
    └── 02_neurons_mlp_and_training.ipynb
```

- `README.md` explains the project and how to run it.
- `notebooks/` contains the two learning notebooks in the order they should be completed.
- `requirements.txt` records the Python packages needed to run the notebooks. It can contain:

```text
numpy
matplotlib
graphviz
ipykernel
notebook
```

- `LICENSE` should contain the applicable license and attribution notices. See the attribution section below before publishing copied or adapted code.

Do not upload your `.venv/` directory. It is created locally during setup and can be recreated by following the instructions above.

---

## What you should see when you run the notebooks

Depending on the notebook cell and the values used, you should encounter:

- Plots of simple mathematical functions.
- Numerical derivative estimates and comparisons with analytical or automatic gradients.
- Printed values and gradients from the `Value` engine.
- A Graphviz diagram of a computation graph, including the data and gradient associated with its nodes.
- A neuron output and the gradients propagated to its inputs, weights, and bias.
- An MLP training log showing the loss at selected training steps.
- A loss curve and predictions that can be compared with the four training targets.

The purpose is to inspect and understand these results, not merely to execute the cells. Try changing an input, weight, learning rate, or network size and observe how the output changes.

## Experiments to try

After the notebooks run successfully, use these small experiments to test your understanding:

1. Change the input values in a simple expression and predict the derivative before running the backward pass.
2. Compare a finite-difference estimate with the automatic gradient using different small step sizes.
3. Reuse the same `Value` in multiple parts of an expression and inspect the accumulated gradient.
4. Change the initial random seed and see how the starting parameters affect training.
5. Try a different learning rate and compare how quickly—or whether—the loss decreases.
6. Change the number of neurons in the hidden layers and observe the effect on the predictions.
7. Remove or change one training example and see how the model responds.

These are learning experiments, not performance benchmarks. A result on four examples does not demonstrate that the network will generalize to unseen data.

---

## What this project does — and does not — demonstrate

**It demonstrates:**

- Scalar-valued reverse-mode automatic differentiation.
- The chain rule and gradient propagation through a computation graph.
- The basic building blocks of a feed-forward neural network.
- A complete, small training loop using gradient descent.

**It does not demonstrate:**

- A production-ready machine-learning framework.
- Fast, vectorized tensor operations or GPU acceleration.
- Training on large datasets or large neural networks.
- Language understanding, document analysis, image recognition, or general-purpose AI capabilities.
- Reliable performance on unseen data from the tiny training example.

The implementation operates on individual scalar values. Real-world machine-learning frameworks use more advanced and efficient systems for tensors, hardware acceleration, large datasets, and model deployment. This project is intended to make the underlying ideas understandable before moving on to tools such as PyTorch.

## Troubleshooting

| Problem | What to check |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and install the missing package into that same environment. Confirm that Jupyter is using the matching kernel. |
| `ExecutableNotFound: failed to execute dot` | Install the Graphviz application, confirm that the directory containing `dot` is on `PATH`, and restart Jupyter. Check with `dot -V`. |
| The wrong Python environment is selected | In Jupyter, change the notebook kernel to **Python (Micrograd Learning Lab)**. |
| Variables or gradients appear inconsistent | Restart the kernel and run every cell from top to bottom. |
| The loss does not decrease as expected | Run the notebook from a clean kernel, check that gradients are reset before each backward pass, and verify that parameters are updated in the negative-gradient direction. |
| A graph does not display | Check both the Python `graphviz` package and the separate Graphviz application. They are both needed for rendering. |

---

## Attribution and original project

This is an educational adaptation and learning resource based on the work and teaching approach of **Andrej Karpathy**.

- **Original project:** [karpathy/micrograd](https://github.com/karpathy/micrograd)
- **Original author:** [Andrej Karpathy](https://github.com/karpathy)

The original Micrograd repository is distributed under the MIT License. If this repository includes code copied or adapted from the original project, preserve the applicable copyright and permission notice and include the original MIT license text in the repository. Clearly identify your own explanations, examples, and modifications as adaptations rather than presenting the original work as entirely your own.

This repository is an independent educational project and is not the official Micrograd repository.

---

## Next steps after completing Micrograd

Once the ideas in this project are clear, a useful next progression is:

1. **PyTorch autograd** — compare the manually built `Value` engine with a widely used tensor-based automatic differentiation system.
2. **Larger neural networks** — learn tensor operations, batches, optimizers, validation, and more realistic datasets.
3. **More advanced architectures** — study convolutional networks, recurrent models, and transformers.
4. **MicroGPT and language models** — explore how tokenization, embeddings, attention, and next-token prediction fit into the broader training process.

The best next step is to understand each operation in this project well enough to explain why it exists and what would happen if it were changed.

---

**If you are learning from this repository:** start with Part 1, work through the code rather than skipping to the final model, and use Part 2 to connect the mathematics to an actual training loop.
