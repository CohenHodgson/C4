<img width="783" height="718" alt="2026-10-24_19-46" src="https://github.com/user-attachments/assets/a087360e-6c28-4e54-a302-05ffe454dd56" />

**Figure 1.1:** Screenshot of `index.html`

# Connect Four AI

A self-play Connect Four AI written in Python 3.12 with PyTorch.
The AI is a small DQN (Deep Q-Network) trained by playing against
itself. You can train a new model from scratch or play against a
pre-trained one.

View "noCom.py" for the un-commented code.

## Requirements

- Python 3.12+
- PyTorch (CPU or GPU)

## Setup

Alternatively, you can now open the `connect4.html` file and play through your browser. Training models still needs to be done through the python interface.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch
```

## Run

```bash
python3 main.py
```

The terminal will prompt you to:

1. Choose an opponent: `Player` or `AI`.
2. If `AI`, choose `train` (start from scratch) or `use`
   (load `models/connect4_model.pth`).
3. Play by entering a column number 1–7 when prompted.

`noCom.py` is the same program with every comment and comment-block
removed. It is generated from `main.py`; edit `main.py`, not `noCom.py`.

## Web interface

```bash
pip install flask
python server.py
```

Then open <http://127.0.0.1:5000>, upload a `.pth` checkpoint from
`models/`, and choose **Play the AI**. `server.py` is a thin Flask
adapter; `backend.py` loads `main.py` as a module and keeps the web
session state, so the DQN and rules are never duplicated. The server is
configured for local use only.

The AI is a pure DQN policy: it selects the legal column with the highest
network Q-value. There is no minimax, opponent simulation, or hand-coded
move selection. The network architecture remains 42 → 128 → 48 → 7.
For the improved checkpoint, use `models/connect4_model.pth`, fine-tuned
from `models/100k.pth` without changing the architecture.

## Evaluate against the heuristic

```bash
python evaluate_heuristic.py --games 1000 --seed 3092026
```

The evaluator alternates which side the AI plays. The baseline takes an
immediate win, blocks an immediate win, and otherwise chooses a legal
column nearest the center, with random tie-breaking. The fine-tuned
`connect4_model.pth` checkpoint won 3,000/3,000 games across balanced runs
with seeds `3092026` and `20261202`. This result is specific to the stated
baseline, not a claim of perfect play.

## Training

Training uses self-play: the same network plays both sides, and
wins are rewarded back to the network. Progress is printed in
batches of 100 games.

To fine-tune the DQN against the win/block/center baseline without
changing the network architecture, run:

```bash
python train_heuristic.py --episodes 10000 --eval-every 1000 --eval-games 400
```

By default, this starts from `models/100k.pth` and saves the best
checkpoint to `models/connect4_model.pth`. At inference, actions are
selected by DQN Q-values only.

To change the number of training games, edit the `train_ai(num_games)`
call near the bottom of `main.py`. The model is saved to
`models/connect4_model.pth` after training finishes.

The `train` option overwrites `models/connect4_model.pth`. Back it up first
if you want to keep the included checkpoint.

Training on CPU takes roughly 1–2 hours for 100,000 games. GPU
(MPS on macOS, CUDA on Linux/Windows) is selected automatically
when available.

## Playing against a pre-trained model

Pre-trained checkpoints (`10k.pth`, `50k.pth`, `100k.pth` and
`connect4_model.pth`) are in `models/`. You can choose `AI` → `use`
at the prompt to load one.

Training from the terminal also loads and saves
`models/connect4_model.pth`.

## Tuning

Search the source for `CHANGE ME` to find tunable settings:

- `BATCH_SIZE`, `GAMMA`, `EPS_START`, `EPS_END`, `EPS_DECAY`, `TAU`, `LR` — the DQN hyperparameters
- `ReplayMemory(400_000)` — replay buffer size
- `train_ai(num_games)` — number of training games

If training feels too slow, try lowering `EPS_DECAY` or reducing
`train_ai(num_games)`.

## Acknowledgments

Thank you to the folks who made the PyTorch Tutorial.

This project follows two official PyTorch tutorials:

- [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
  for the general PyTorch workflow: tensors, model definition and optimization.
- [Reinforcement Learning (DQN) Tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)
  for the DQN architecture: replay memory, target network and the optimization loop (optimize_model).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE)
for the full text.

Portions of this project are adapted from the official PyTorch tutorials,
which are licensed under BSD 3-Clause. Full notice is in the LICENSE file.
