# Adversarial Attacks on MNIST

Train a small convolutional classifier on MNIST, then attack it with three
hand-implemented white-box adversarial attacks (FGSM, I-FGSM/PGD, MI-FGSM) and
report the **Attack Success Rate (ASR)** at several perturbation budgets. The
attacks are all untargeted, ℓ∞-bounded, and operate directly in `[0, 1]` pixel
space — no external attack libraries are used.

## Project layout

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── utils.py      # device selection + MNIST loaders ([0,1], no normalization)
│   ├── model.py      # SmallCNN classifier
│   ├── train.py      # training loop -> checkpoints/model.pt
│   ├── attacks.py    # fgsm / pgd / mi_fgsm implemented from scratch
│   └── evaluate.py   # clean accuracy + ASR sweep -> results/
├── tests/
│   └── test_attacks.py
├── checkpoints/      # model.pt is written here (gitignored)
└── results/          # results.json + results.md
```

## Setup

```bash
pip install -r requirements.txt
```

The dataset is downloaded automatically to `./data/` on first run (gitignored).
The code auto-detects the best device: CUDA → Apple MPS → CPU.

## Train

```bash
python src/train.py                       # defaults: 5 epochs, batch 128, lr 1e-3
python src/train.py --epochs 3 --lr 1e-3  # override any of --epochs/--batch-size/--lr
```

Prints train loss and test accuracy each epoch and saves weights to
`checkpoints/model.pt`.

## Evaluate

```bash
python src/evaluate.py                          # uses checkpoints/model.pt
python src/evaluate.py --checkpoint path/to.pt --batch-size 256
```

Computes clean accuracy, then sweeps {FGSM, I-FGSM, PGD, MI-FGSM} × ε∈{0.1, 0.2,
0.3} over the full test set. Writes `results/results.json` (structured) and
`results/results.md` (markdown table), and prints a table to stdout.

## Tests

```bash
pytest tests/ -v
```

The tests use a tiny random model and synthetic data (no checkpoint/download
needed) to verify the ε-ball bound, the `[0,1]` range, single-step FGSM
magnitude, PGD randomness, and that each attack increases the loss.

## The attacks

Let `J(θ, x, y)` be the cross-entropy loss and `ε` the ℓ∞ budget. All attacks
clip back to `[0, 1]` after every step and keep `‖x_adv − x‖∞ ≤ ε`.

**FGSM** (Fast Gradient Sign Method) — one step in the gradient-sign direction:

```
x_adv = clip( x + ε · sign(∇ₓ J(θ, x, y)), 0, 1 )
```

**I-FGSM / PGD** — iterate FGSM with a smaller step α, re-projecting into the
ε-ball around the original `x` each step:

```
x₀     = x                 (I-FGSM)   or   x + Uniform(−ε, ε)   (PGD)
x_{t+1} = clip_[0,1]( Π_ε( x_t + α · sign(∇ₓ J) ) )
```

`random_start=False` gives I-FGSM; `random_start=True` gives PGD. Here α = ε/10,
40 steps.

**MI-FGSM** (Momentum Iterative FGSM) — accumulate a momentum term on the
ℓ1-normalized gradient to stabilize the update direction:

```
g_{t+1} = μ · g_t + ∇ₓ J / ‖∇ₓ J‖₁
x_{t+1} = clip_[0,1]( Π_ε( x_t + α · sign(g_{t+1}) ) )
```

Here α = ε/10, 10 steps, decay μ = 1.0.

**Attack Success Rate (ASR)** is measured the standard way: among test samples
the model *originally classifies correctly*, the fraction it misclassifies after
the attack.

## Results

<!-- RESULTS-START -->
Evaluated over the full MNIST test set (10,000 images). Attack Success Rate
(ASR) = fraction of originally-correct samples that become misclassified.

**Clean test accuracy:** 98.80%

| Attack  | ε=0.1  | ε=0.2  | ε=0.3   |
| ------- | ------ | ------ | ------- |
| FGSM    | 10.66% | 50.75% | 85.89%  |
| I-FGSM  | 32.91% | 99.96% | 100.00% |
| PGD     | 32.18% | 99.98% | 100.00% |
| MI-FGSM | 17.84% | 91.83% | 99.97%  |

The iterative attacks (I-FGSM, PGD) almost fully break the model by ε=0.2, while
single-step FGSM is weaker; MI-FGSM sits in between. See `results/results.json`
and `results/results.md` for the machine-readable outputs.
<!-- RESULTS-END -->
