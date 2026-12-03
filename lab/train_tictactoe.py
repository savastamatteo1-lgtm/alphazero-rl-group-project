import logging
import random

import coloredlogs
import numpy as np
import torch

from Coach import Coach
from tictactoe.TicTacToeGame import TicTacToeGame as Game
from tictactoe.pytorch.NNet import NNetWrapper as nn
from utils import *

"""
Trains a TicTacToe network. Run from the repository root:

    python -m lab.train_tictactoe

Same loop as main.py; checkpoints go to ./temp/tictactoe/.
"""

log = logging.getLogger(__name__)

coloredlogs.install(level='INFO')  # Change this to DEBUG to see more info.

args = dotdict({
    'numIters': 20,
    'numEps': 50,               # Number of complete self-play games to simulate during a new iteration.
    'tempThreshold': 4,         # TicTacToe games last at most 9 moves, so explore only the first few.
    'updateThreshold': 0.6,     # During arena playoff, new neural net will be accepted if threshold or more of games are won.
    'maxlenOfQueue': 200000,    # Number of game examples to train the neural networks.
    'numMCTSSims': 25,          # Number of games moves for MCTS to simulate.
    'arenaCompare': 40,         # Number of games to play during arena play to determine if new net will be accepted.
    'cpuct': 1,

    'checkpoint': './temp/tictactoe/',
    'load_model': False,
    'load_folder_file': ('./temp/tictactoe/', 'best.pth.tar'),
    'numItersForTrainExamplesHistory': 10,

    'seed': 0,
    'numThreads': 4,            # Leave cores free for the rest of the machine.
})


def main():
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.numThreads)

    log.info('Loading %s...', Game.__name__)
    g = Game()

    log.info('Loading %s...', nn.__name__)
    nnet = nn(g)

    if args.load_model:
        log.info('Loading checkpoint "%s/%s"...', args.load_folder_file[0], args.load_folder_file[1])
        nnet.load_checkpoint(args.load_folder_file[0], args.load_folder_file[1])
    else:
        log.warning('Not loading a checkpoint!')

    log.info('Loading the Coach...')
    c = Coach(g, nnet, args)

    if args.load_model:
        log.info("Loading 'trainExamples' from file...")
        c.loadTrainExamples()

    log.info('Starting the learning process 🎉')
    c.learn()


if __name__ == "__main__":
    main()
