import logging
import os

import coloredlogs
import matplotlib.pyplot as plt
import numpy as np

from MCTS import MCTS
from tictactoe.TicTacToeGame import TicTacToeGame
from tictactoe.pytorch.NNet import NNetWrapper as NNet
from utils import *

"""
Draws the MCTS tree of a TicTacToe position, and the policy at its root.
Run from the repository root:

    python -m lab.viz_mcts

Each box is a position, with O for the player to move at the root. An edge is a
move: its width is the visit count N, its colour the value Q for the player
moving there (green is good for them), and a red box is a finished game.
The bars show the network prior P next to the search result pi.
"""

log = logging.getLogger(__name__)

coloredlogs.install(level='INFO')

args = dotdict({
    'numMCTSSims': 50,
    'cpuct': 1.0,

    'moves': [],                # Actions played from the empty board, e.g. [4, 0] to study a position.
    'checkpoint': ('./temp/tictactoe/', 'best.pth.tar'),    # None draws an untrained network.
    'maxDepth': 3,
    'topK': 3,                  # Children drawn per box, the most visited ones.
    'output': './lab/runs/mcts_tree.png',
    'show': False,
})

MARK = {1: 'O', -1: 'X', 0: '.'}


def buildTree(mcts, game, board, depth=0):
    """Reads the tree out of the MCTS dictionaries, starting from a canonical board."""
    s = game.stringRepresentation(board)
    node = {'board': board, 'depth': depth, 'N': mcts.Ns.get(s, 0), 'ended': mcts.Es.get(s, 0) != 0, 'kids': []}
    if depth < args.maxDepth:
        visited = [(a, mcts.Nsa[(s, a)]) for a in range(game.getActionSize()) if (s, a) in mcts.Nsa]
        for a, n in sorted(visited, key=lambda e: -e[1])[:args.topK]:
            nextBoard, nextPlayer = game.getNextState(board, 1, a)
            node['kids'].append({'a': a, 'N': n, 'Q': float(np.squeeze(mcts.Qsa[(s, a)])),    # predict() returns v as a 1-element array
                                 'node': buildTree(mcts, game, game.getCanonicalForm(nextBoard, nextPlayer), depth + 1)})
    return node


def place(node, leaves):
    """Gives every box an x: leaves side by side, parents above the middle of their children."""
    if not node['kids']:
        node['x'] = leaves[0]
        leaves[0] += 1
    else:
        for k in node['kids']:
            place(k['node'], leaves)
        node['x'] = np.mean([k['node']['x'] for k in node['kids']])


def draw(ax, node, rootN):
    sign = (-1) ** node['depth']    # the canonical board flips colours after every move
    text = '\n'.join(' '.join(MARK[int(v * sign)] for v in row) for row in node['board'])
    for k in node['kids']:
        child = k['node']
        ax.plot([node['x'], child['x']], [-node['depth'], -child['depth']], zorder=1,
                lw=0.5 + 8 * k['N'] / rootN, color=plt.cm.RdYlGn((k['Q'] + 1) / 2))
        ax.text(node['x'] + 0.65 * (child['x'] - node['x']), -node['depth'] - 0.65, 'a=%d N=%d\nQ=%+.2f' % (k['a'], k['N'], k['Q']),
                ha='center', va='center', fontsize=6, zorder=3, bbox=dict(boxstyle='round', fc='white', ec='none', alpha=0.8))
        draw(ax, child, rootN)
    ax.text(node['x'], -node['depth'], text, ha='center', va='center', family='monospace', fontsize=7, zorder=2,
            bbox=dict(boxstyle='round', fc='white', ec='red' if node['ended'] else 'black'))


def main():
    g = TicTacToeGame()
    nnet = NNet(g)
    if args.checkpoint:
        nnet.load_checkpoint(*args.checkpoint)
    else:
        log.warning('Not loading a checkpoint!')

    board, player = g.getInitBoard(), 1
    for a in args.moves:
        board, player = g.getNextState(board, player, a)
    canonicalBoard = g.getCanonicalForm(board, player)

    mcts = MCTS(g, nnet, args)
    pi = mcts.getActionProb(canonicalBoard, temp=1)
    root = buildTree(mcts, g, canonicalBoard)
    leaves = [0]
    place(root, leaves)

    fig, (axTree, axBars) = plt.subplots(1, 2, figsize=(min(40, 1.3 * leaves[0] + 5), 7), gridspec_kw={'width_ratios': [leaves[0] + 1, 2]})
    draw(axTree, root, max(root['N'], 1))
    axTree.set_title('%d simulations, %s' % (args.numMCTSSims, args.checkpoint[1] if args.checkpoint else 'untrained network'))
    axTree.axis('off')
    axTree.margins(0.05)

    prior = mcts.Ps[g.stringRepresentation(canonicalBoard)]
    actions = np.arange(g.getActionSize())
    axBars.bar(actions - 0.2, prior, width=0.4, label='prior P (network)')
    axBars.bar(actions + 0.2, pi, width=0.4, label='pi (search)')
    axBars.set_xticks(actions)
    axBars.set_xlabel('action')
    axBars.legend()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    log.info('Saved %s', args.output)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
