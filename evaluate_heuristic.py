"""Measure the AI against the project's simple win/block/center baseline."""

import argparse
import random
from pathlib import Path

import torch

import main as c4


def winning_column(board, player):
    for column in c4.get_legal_actions(board):
        candidate = [row[:] for row in board]
        row = c4.make_move(candidate, column, player)
        if row is not None and c4.check_win(candidate, (row, column)) == player:
            return column
    return None


def heuristic_move(board, player):
    column = winning_column(board, player)
    if column is not None:
        return column

    column = winning_column(board, 3 - player)
    if column is not None:
        return column

    return min(
        c4.get_legal_actions(board),
        key=lambda col: abs(col - 3) + random.random() * 0.5,
    )


def play_game(ai_player):
    board = [[0] * c4.columns for _ in range(c4.rows)]
    player = 1

    while True:
        legal_actions = c4.get_legal_actions(board)
        if not legal_actions:
            return "draw"

        if player == ai_player:
            column = c4.choose_ai_action(board, player)
        else:
            column = heuristic_move(board, player)

        if column not in legal_actions:
            raise RuntimeError(f"AI selected illegal column: {column}")

        row = c4.make_move(board, column, player)
        winner = c4.check_win(board, (row, column))
        if winner:
            return "win" if winner == ai_player else "loss"

        player = 3 - player


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=project_dir / "models" / "connect4_model.pth",
        help="checkpoint to evaluate",
    )
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=3092026)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    c4.policy_net.load_state_dict(
        torch.load(args.model, map_location=c4.device, weights_only=True)
    )
    c4.policy_net.eval()

    results = {
        1: {"win": 0, "loss": 0, "draw": 0},
        2: {"win": 0, "loss": 0, "draw": 0},
    }
    for game in range(args.games):
        ai_player = 1 if game % 2 == 0 else 2
        outcome = play_game(ai_player)
        results[ai_player][outcome] += 1

    wins = results[1]["win"] + results[2]["win"]
    losses = results[1]["loss"] + results[2]["loss"]
    draws = results[1]["draw"] + results[2]["draw"]

    print("AI as player 1:", results[1])
    print("AI as player 2:", results[2])
    print(f"Total: {wins}W {losses}L {draws}D")
    print(f"Win rate (draws count as non-wins): {wins / args.games:.1%}")
    if wins + losses:
        print(f"Win rate excluding draws: {wins / (wins + losses):.1%}")


if __name__ == "__main__":
    main()
