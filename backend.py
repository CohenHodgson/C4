"""Web adapter for the Connect 4 project.

The DQN, training loop and game rules live in one place: ``main.py``.
This module loads that file as a module and exposes the small amount of
session state the browser needs. It deliberately contains no second copy of
the network or the rules.
"""

import importlib.util
import os
import uuid
from pathlib import Path

C4_PATH = Path(__file__).resolve().with_name("main.py")
_spec = importlib.util.spec_from_file_location("connect4_core", C4_PATH)
c4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c4)

torch = c4.torch
device = c4.device
rows, columns = c4.rows, c4.columns

web_games = {}
loaded_model_name = None


def load_web_model(path, display_name=None):
    """Load a checkpoint into the shared network used by the web app."""
    global loaded_model_name

    state_dict = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state_dict, dict) and isinstance(state_dict.get("state_dict"), dict):
        state_dict = state_dict["state_dict"]

    c4.policy_net.load_state_dict(state_dict)
    c4.policy_net.eval()
    loaded_model_name = display_name or os.path.basename(path)
    return loaded_model_name


def _empty_web_board():
    return [[0 for _ in range(columns)] for _ in range(rows)]


def _web_legal_actions(game_state):
    return c4.get_legal_actions(game_state["board"])


def _serialise_web_game(game_state):
    return {
        "game_id": game_state["id"],
        "board": game_state["board"],
        "turn": game_state["turn"],
        "mode": game_state["mode"],
        "human_player": game_state["human_player"],
        "game_over": game_state["game_over"],
        "winner": game_state["winner"],
        "winning_cells": game_state["winning_cells"],
        "last_move": game_state["last_move"],
        "q_values": game_state["q_values"],
        "model_name": loaded_model_name,
    }


def _winning_cells(board_state, y, x, player):
    cells = {(y, x)}

    for dy, dx in c4.directions.values():
        line = {(y, x)}
        for sign in (-1, 1):
            ny, nx = y + sign * dy, x + sign * dx
            while c4.in_bounds(ny, nx) and board_state[ny][nx] == player:
                line.add((ny, nx))
                ny += sign * dy
                nx += sign * dx
        if len(line) >= c4.win_length:
            cells = line
            break

    return [list(cell) for cell in sorted(cells)]


def _finish_web_move(game_state, col, player):
    row = c4.make_move(game_state["board"], col, player)
    if row is None:
        raise ValueError("That column is full.")

    game_state["last_move"] = [row, col]
    winner = c4.check_win(game_state["board"], (row, col))

    if winner:
        game_state["game_over"] = True
        game_state["winner"] = winner
        game_state["winning_cells"] = _winning_cells(game_state["board"], row, col, player)
    elif not c4.get_legal_actions(game_state["board"]):
        game_state["game_over"] = True
        game_state["winner"] = 0
    else:
        game_state["turn"] = 3 - player


def _web_ai_move(game_state):
    if loaded_model_name is None:
        raise ValueError("Upload a trained .pth model first.")

    player = game_state["turn"]
    state = c4.get_state(game_state["board"], player).to(device)
    legal = _web_legal_actions(game_state)

    with torch.no_grad():
        q_values = c4.policy_net(state)[0].detach().cpu().tolist()

    game_state["q_values"] = [
        float(q_values[col]) if col in legal else None for col in range(columns)
    ]
    col = c4.choose_ai_action(game_state["board"], player)
    _finish_web_move(game_state, col, player)


def new_web_game(mode="pvp", human_player=1, first=1):
    if mode not in {"pvp", "ai"}:
        raise ValueError("Invalid game mode.")
    if mode == "ai" and loaded_model_name is None:
        raise ValueError("Upload a trained model before starting an AI game.")

    try:
        human_player, first = int(human_player), int(first)
    except (TypeError, ValueError):
        raise ValueError("Player selections must be 1 or 2.")

    if human_player not in (1, 2) or first not in (1, 2):
        raise ValueError("Player selections must be 1 or 2.")

    game_state = {
        "id": str(uuid.uuid4()),
        "board": _empty_web_board(),
        "turn": first,
        "mode": mode,
        "human_player": human_player,
        "game_over": False,
        "winner": 0,
        "winning_cells": [],
        "last_move": None,
        "q_values": None,
    }
    web_games[game_state["id"]] = game_state

    if mode == "ai" and first != human_player:
        _web_ai_move(game_state)

    return _serialise_web_game(game_state)


def web_move(game_id, column):
    game_state = web_games.get(str(game_id))
    if game_state is None:
        raise KeyError("Game not found. Start a new game.")
    if game_state["game_over"]:
        raise ValueError("This game is already over.")

    try:
        col = int(column)
    except (TypeError, ValueError):
        raise ValueError("Choose a column from 1 to 7.")

    if not 0 <= col < columns:
        raise ValueError("Choose a column from 1 to 7.")
    if col not in _web_legal_actions(game_state):
        raise ValueError("That column is full.")
    if game_state["mode"] == "ai" and game_state["turn"] != game_state["human_player"]:
        raise ValueError("It is the AI's turn.")

    game_state["q_values"] = None
    _finish_web_move(game_state, col, game_state["turn"])

    if game_state["mode"] == "ai" and not game_state["game_over"]:
        _web_ai_move(game_state)

    return _serialise_web_game(game_state)
