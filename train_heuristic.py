import argparse
import copy
import random
import time
from collections import deque
from pathlib import Path

import torch
from torch import nn
import torch.optim as optim


PROJECT = Path(__file__).resolve().parent
import main as c4

device = c4.device
torch.set_num_threads(1)

BATCH_SIZE = 128
GAMMA = 0.99
TAU = 0.005
LEARNING_RATE = 5e-5
EPSILON_START = 0.20
EPSILON_END = 0.02
EPSILON_DECAY = 100_000
REPLAY_CAPACITY = 200_000
WARMUP_TRANSITIONS = 2_000

memory = deque(maxlen=REPLAY_CAPACITY)
training_steps = 0


def empty_board():
    return [[0] * c4.columns for _ in range(c4.rows)]


def winning_column(board, player):
    for column in c4.get_legal_actions(board):
        candidate = [row[:] for row in board]
        row = c4.make_move(candidate, column, player)
        if row is not None and c4.check_win(candidate, (row, column)) == player:
            return column
    return None


def heuristic_move(board, player, rng=random):
    column = winning_column(board, player)
    if column is not None:
        return column

    column = winning_column(board, 3 - player)
    if column is not None:
        return column

    return min(
        c4.get_legal_actions(board),
        key=lambda col: abs(col - 3) + rng.random() * 0.5,
    )


def greedy_move(model, board, player):
    legal_actions = c4.get_legal_actions(board)
    state = c4.get_state(board, player).to(device)
    with torch.no_grad():
        q_values = model(state)[0].clone()
    for column in range(c4.columns):
        if column not in legal_actions:
            q_values[column] = float("-inf")
    return int(q_values.argmax().item())


def epsilon_greedy_move(model, board, player):
    global training_steps
    legal_actions = c4.get_legal_actions(board)
    epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * max(
        0.0, 1.0 - training_steps / EPSILON_DECAY
    )
    training_steps += 1
    if random.random() < epsilon:
        return random.choice(legal_actions)
    return greedy_move(model, board, player)


def optimize(model, target, optimizer):
    if len(memory) < max(BATCH_SIZE, WARMUP_TRANSITIONS):
        return

    batch = random.sample(memory, BATCH_SIZE)
    states = torch.cat([item[0] for item in batch]).to(device)
    actions = torch.tensor(
        [item[1] for item in batch], device=device, dtype=torch.long
    ).unsqueeze(1)
    rewards = torch.tensor(
        [item[2] for item in batch], device=device, dtype=torch.float32
    )

    state_action_values = model(states).gather(1, actions).squeeze(1)
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    non_final = [item[3] for item in batch if item[3] is not None]

    if non_final:
        non_final_mask = torch.tensor(
            [item[3] is not None for item in batch],
            device=device,
            dtype=torch.bool,
        )
        next_states = torch.cat(non_final).to(device)
        with torch.no_grad():
            next_q_values = target(next_states)
            legal_mask = next_states[:, 0, :] == 0
            next_q_values = next_q_values.masked_fill(
                ~legal_mask, float("-inf")
            )
            next_state_values[non_final_mask] = next_q_values.max(dim=1).values

    # Each stored transition returns to the same AI player after the heuristic move.
    expected_values = rewards + GAMMA * next_state_values
    loss = nn.functional.smooth_l1_loss(state_action_values, expected_values)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_value_(model.parameters(), 1.0)
    optimizer.step()

    with torch.no_grad():
        for target_parameter, policy_parameter in zip(
            target.parameters(), model.parameters()
        ):
            target_parameter.mul_(1.0 - TAU).add_(policy_parameter * TAU)


def remember(model, target, optimizer, state, action, reward, next_state):
    memory.append((state.cpu(), action, reward, None if next_state is None else next_state.cpu()))
    optimize(model, target, optimizer)


def play_training_episode(model, target, optimizer):
    board = empty_board()
    ai_player = random.choice((1, 2))
    player = 1
    pending = None

    while True:
        legal_actions = c4.get_legal_actions(board)
        if not legal_actions:
            if pending is not None:
                remember(model, target, optimizer, pending[0], pending[1], 0.0, None)
            return

        if player == ai_player:
            state = c4.get_state(board, ai_player)
            action = epsilon_greedy_move(model, board, ai_player)
            row = c4.make_move(board, action, ai_player)
            winner = c4.check_win(board, (row, action))

            if winner == ai_player:
                remember(model, target, optimizer, state, action, 1.0, None)
                return
            if not c4.get_legal_actions(board):
                remember(model, target, optimizer, state, action, 0.0, None)
                return

            pending = (state, action)
            player = 3 - ai_player
            continue

        opponent_action = heuristic_move(board, player)
        row = c4.make_move(board, opponent_action, player)
        winner = c4.check_win(board, (row, opponent_action))

        if winner == player:
            if pending is not None:
                remember(model, target, optimizer, pending[0], pending[1], -1.0, None)
            return
        if not c4.get_legal_actions(board):
            if pending is not None:
                remember(model, target, optimizer, pending[0], pending[1], 0.0, None)
            return

        if pending is None:
            player = ai_player
            continue

        next_state = c4.get_state(board, ai_player)
        remember(model, target, optimizer, pending[0], pending[1], 0.0, next_state)
        pending = None
        player = ai_player


def evaluate(model, games, seed):
    rng = random.Random(seed)
    results = {
        1: {"W": 0, "L": 0, "D": 0},
        2: {"W": 0, "L": 0, "D": 0},
    }

    for game in range(games):
        ai_player = 1 if game % 2 == 0 else 2
        board = empty_board()
        player = 1

        while True:
            legal_actions = c4.get_legal_actions(board)
            if not legal_actions:
                results[ai_player]["D"] += 1
                break

            if player == ai_player:
                action = greedy_move(model, board, player)
            else:
                action = heuristic_move(board, player, rng)

            row = c4.make_move(board, action, player)
            winner = c4.check_win(board, (row, action))
            if winner:
                results[ai_player]["W" if winner == ai_player else "L"] += 1
                break
            player = 3 - player

    wins = results[1]["W"] + results[2]["W"]
    losses = results[1]["L"] + results[2]["L"]
    draws = results[1]["D"] + results[2]["D"]
    return results, wins, losses, draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=1_000)
    parser.add_argument("--eval-games", type=int, default=400)
    parser.add_argument("--seed", type=int, default=24061202)
    parser.add_argument(
        "--initial-model",
        type=Path,
        default=PROJECT / "models" / "100k.pth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "models" / "connect4_model.pth",
    )
    args = parser.parse_args()
    if args.output.resolve() == args.initial_model.resolve():
        raise SystemExit("Output must not overwrite the initial checkpoint.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = c4.NeuralNetwork().to(device)
    policy.load_state_dict(
        torch.load(args.initial_model, map_location=device, weights_only=True)
    )
    target = copy.deepcopy(policy)
    target.eval()
    optimizer = optim.AdamW(
        policy.parameters(), lr=LEARNING_RATE, amsgrad=True
    )

    best_rate = -1.0
    best_state = None
    best_source = None
    started = time.time()

    initial, wins, losses, draws = evaluate(
        policy, args.eval_games, args.seed + 1
    )
    best_rate = wins / args.eval_games
    best_state = copy.deepcopy(policy.state_dict())
    best_source = "initial"
    print(
        f"initial: {wins}W {losses}L {draws}D "
        f"({wins / args.eval_games:.1%}); sides={initial}",
        flush=True,
    )

    if args.output.exists():
        existing = c4.NeuralNetwork().to(device)
        existing.load_state_dict(
            torch.load(args.output, map_location=device, weights_only=True)
        )
        existing_results, existing_wins, existing_losses, existing_draws = evaluate(
            existing, args.eval_games, args.seed + 2
        )
        existing_rate = existing_wins / args.eval_games
        print(
            f"existing output: {existing_wins}W {existing_losses}L "
            f"{existing_draws}D ({existing_rate:.1%}); "
            f"sides={existing_results}",
            flush=True,
        )
        if existing_rate >= best_rate:
            best_rate = existing_rate
            best_state = copy.deepcopy(existing.state_dict())
            best_source = "existing"

    for episode in range(1, args.episodes + 1):
        play_training_episode(policy, target, optimizer)

        if episode % args.eval_every == 0:
            results, wins, losses, draws = evaluate(
                policy, args.eval_games, args.seed + episode + 1
            )
            rate = wins / args.eval_games
            line = (
                f"episode {episode:6d} | {wins:3d}W {losses:3d}L "
                f"{draws:3d}D ({rate:5.1%}) | sides={results} "
                f"| {time.time() - started:6.0f}s"
            )
            print(line, flush=True)
            if rate > best_rate:
                best_rate = rate
                best_state = copy.deepcopy(policy.state_dict())
                best_source = "trained"
                print(f"  new best checkpoint: {best_rate:.1%}", flush=True)

    if best_source != "existing":
        torch.save(best_state, args.output)
        print(f"saved best checkpoint to {args.output}", flush=True)
    else:
        print(f"kept existing checkpoint at {args.output}", flush=True)
    print(f"done; best observed win rate: {best_rate:.1%}", flush=True)


if __name__ == "__main__":
    main()
