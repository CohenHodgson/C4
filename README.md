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

Alternatively, you can now open the `index.html` file and play through your browser. Training models still needs to be done through the python interface.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch
```

## Play in terminal

```bash
python3 main.py
```

The terminal will prompt you to:

1. Choose an opponent: `Player` or `AI`.
2. If `AI`, choose `train` (start from scratch) or `use`
   (load `models/connect4_model.pth`).
3. Play by entering a column number 1–7 when prompted.

`noCom.py` is the same program with all comments removed.

## Play from web interface

```bash
pip install flask
python3 server.py
```

Then open <http://127.0.0.1:5000>, upload a `.pth` file from
`models/`, and choose "Play the AI"

## Playing against a pre-trained model

Pre-trained models (`10k.pth`, `50k.pth`, `100k.pth` and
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


## Heuristic Training

### Evaluate against the heuristic

```bash
python3 evaluate_heuristic.py --games 1000 --seed 3092026
```

The evaluator alternates which side the AI plays. The baseline takes an
immediate win, blocks an immediate win, and otherwise chooses a legal
column nearest the center, with random tie-breaking.

### Training

Training uses self-play: the same network plays both sides, and
wins are rewarded back to the network. Progress is printed in
batches of 100 games.

To fine-tune the DQN against the win/block/center baseline without
changing the network architecture, run:

```bash
python3 train_heuristic.py --episodes 10000 --eval-every 1000 --eval-games 400
```

By default, this starts from `models/100k.pth` and saves the best
model to `models/connect4_model.pth`.

The `train` option overwrites `models/connect4_model.pth`.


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
