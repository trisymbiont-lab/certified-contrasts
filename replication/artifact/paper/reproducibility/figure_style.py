"""Shared print-scale styling for manuscript vector figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

BLUE = '#253A72'
# Historical constant names are retained for existing plot imports.
ORANGE = '#941919'
PURPLE = '#555555'
INK = '#202020'
GRAY = '#666666'

def style():
    # Embed actual Times on Windows; STIX supplies compatible serif glyphs on
    # machines without Times. Math uses the same family as the surrounding text.
    try:
        font_manager.findfont('Times New Roman', fallback_to_default=False)
        family = 'Times New Roman'
    except ValueError:
        family = 'STIXGeneral'
    plt.rcParams.update({'font.family': 'serif', 'font.serif': [family], 'font.size': 9,
        'mathtext.fontset': 'custom', 'mathtext.rm': family,
        'mathtext.it': family + ':italic', 'mathtext.bf': family + ':bold',
        'mathtext.bfit': family + ':italic:bold', 'mathtext.sf': family,
        'mathtext.fallback': 'stix',
        'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5, 'legend.fontsize': 8.5, 'text.color': INK,
        'axes.labelcolor': INK, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .65,
        'xtick.major.width': .65, 'ytick.major.width': .65,
        'pdf.fonttype': 42, 'ps.fonttype': 42})

def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', color='#E4E4E4', linewidth=.45)
    ax.set_axisbelow(True)

def title(ax, text, pad=9):
    ax.set_title(text, loc='left', weight='bold', pad=pad)

def save(fig, stem):
    from pathlib import Path
    path=Path('paper/figures')/stem
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.04)
    fig.savefig(path.with_suffix('.png'), dpi=220, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)
