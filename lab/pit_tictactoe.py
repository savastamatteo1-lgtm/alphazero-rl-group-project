import numpy as np

from Arena import Arena
from MCTS import MCTS
from tictactoe.TicTacToeGame import TicTacToeGame
from tictactoe.TicTacToePlayers import *
from tictactoe.pytorch.NNet import NNetWrapper as NNet
from utils import *

"""
Plays the trained TicTacToe network, against you or against the random player.
Run from the repository root:

    python -m lab.pit_tictactoe

You and the network swap sides between the two games. O moves first, and you
enter a move as "row column", for example "1 1" for the centre.
"""

human_vs_cpu = True

g = TicTacToeGame()

# all players
rp = RandomPlayer(g).play
human = HumanTicTacToePlayer(g).play


def hp(board):
    # The repo's human player crashes on malformed input; ask again instead.
    while True:
        try:
            return human(board)
        except ValueError:
            print('Type the row and the column with a space between them, for example "1 1".')


# nnet players
n1 = NNet(g)
n1.load_checkpoint('./temp/tictactoe/', 'best.pth.tar')
args1 = dotdict({'numMCTSSims': 50, 'cpuct': 1.0})
mcts1 = MCTS(g, n1, args1)
n1p = lambda x: np.argmax(mcts1.getActionProb(x, temp=0))

if human_vs_cpu:
    arena = Arena(n1p, hp, g, display=TicTacToeGame.display)
    print(arena.playGames(2, verbose=True))
else:
    arena = Arena(n1p, rp, g, display=TicTacToeGame.display)
    print(arena.playGames(100, verbose=False))
