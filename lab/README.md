# lab: training and inspecting AlphaZero on TicTacToe

Scripts that train a PyTorch network on TicTacToe with the repository's own `Coach`, `MCTS` and `Arena`, draw the search tree, and let you play against the result. Nothing here changes the shared code. The network lives next to the game, in `tictactoe/pytorch/`, mirroring `othello/pytorch/`.

## Setup

Python 3.12 is the safe choice for PyTorch. From the repository root:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r lab/requirements.txt
```

Run every script from the repository root with `python -m`. Files such as `othello/pytorch/NNet.py` rely on the root being on `sys.path`.

## Scripts

| Script | What it does |
|---|---|
| `lab/train_tictactoe.py` | The loop of `main.py` for TicTacToe: seeded, 4 threads, 20 iterations of 50 self-play games with 25 simulations. Checkpoints go to `./temp/tictactoe/` (ignored by git). Takes about 10 minutes on an M4 laptop. |
| `lab/viz_mcts.py` | Draws the MCTS tree of a position and the root policy. |
| `lab/pit_tictactoe.py` | Play the trained network, or pit it against the random player. |

### Train

```bash
python -m lab.train_tictactoe
```

The best network is saved as `./temp/tictactoe/best.pth.tar`. Hyperparameters are in the `args` block at the top of the script, in the same style as `main.py`.

### Look inside the search

```bash
python -m lab.viz_mcts
```

The picture is saved to `lab/runs/mcts_tree.png`. Each box is a position, with O for the player to move at the root. Edge width is the visit count `N`, edge colour is the value `Q` for the player moving there (green is good for them), and a red box is a finished game. The bars compare the network prior `P` with the search result `pi`.

The `args` block at the top of `lab/viz_mcts.py` controls it:

| Setting | Meaning |
|---|---|
| `numMCTSSims` | Simulations run before drawing. |
| `moves` | Actions played from the empty board, for example `[4, 0]`, to study a position. |
| `checkpoint` | The network to load. `None` draws an untrained network. |
| `maxDepth`, `topK` | How deep to draw, and how many of the most visited children per box. |

### Play against the network

```bash
python -m lab.pit_tictactoe
```

You play two games and swap sides between them. Enter a move as `row column` with a space, for example `1 1` for the centre. The board shows empty squares as `-`. To pit the network against the random player instead, set `human_vs_cpu = False` at the top of the script.

The network moves with MCTS (`numMCTSSims` is 50 in the script). To see the raw network without search, pass a player built from `NNetWrapper.predict` to `Arena` instead of the MCTS one.

## The network

`tictactoe/pytorch/TicTacToeNNet.py` is four convolution blocks (64 channels, BatchNorm, ReLU), two fully connected layers (1024 and 512, with BatchNorm and dropout 0.3), and two heads: a log-softmax policy over the 10 actions (9 squares and a pass) and a `tanh` value. It has 712,011 parameters. `tictactoe/pytorch/NNet.py` wraps it for training and prediction (Adam, learning rate 1e-3, batch 64, 10 epochs per iteration).

## Results of the first run

Measured on the saved network against exact minimax over all 4,520 reachable positions, and in 100-game matches (sides alternating):

| Player | vs random (W / L / D) | vs perfect play (W / L / D) |
|---|---|---|
| network alone | 85 / 1 / 14 | 0 / 9 / 91 |
| network + MCTS (25 simulations) | 90 / 1 / 9 | 0 / 16 / 84 |

The policy picks a minimax-optimal move in 90.9% of positions, and the value head has the right sign on 79.4% of the decisive ones. The network is not perfect.

The arena step of `Coach.learn` rejects a new network when no game is decisive. With deterministic play every match was 40 draws, so 17 of 20 iterations were rejected, and only iterations 1, 3 and 17 were accepted. This is one run with one seed. The script that computed the minimax numbers is not part of this folder.

## Notes

- `tictactoe/TicTacToeGame.py` calls `board.tobytes()` instead of `board.tostring()`, which NumPy 2 removed. The other games in the repository still use `tostring()` and fail on NumPy 2.
- `NNet.predict` returns the value as a 1-element array, so the `Q` values stored by `MCTS` are arrays. `viz_mcts.py` converts them to floats.
- `lab/runs/` holds logs and pictures and is ignored by git, locally.
