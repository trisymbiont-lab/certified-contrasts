"""Draw the actual IHDP 005 fold-1 DAGs after independent certificate replay.

No fits or graph simplifications are introduced here. Node identities, edges,
coefficients, and both roots come from the archived rational programs. The
layout alone is computed for display. Run from the repository root.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from figure_style import style, save, BLUE, ORANGE, INK, GRAY
from rational_contrast import from_dict, norm, nodes, size
from verify_rational_certificates import verify

CERTIFICATE = Path('results/certification-rational-30-v1/s_ihdp_sim_005.json')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def serialize_pair(roots, feature_names):
    order = list(dict.fromkeys(q for root in roots for q in nodes(root)))
    ids = {q: i for i, q in enumerate(order)}
    rows, edges = [], []
    for q in order:
        row = {'id': ids[q], 'kind': q.kind, 'children': [ids[c] for c in q.kids]}
        if q.index is not None:
            row.update(index=q.index, feature=feature_names[q.index])
        if q.value is not None:
            row['coefficient'] = str(q.value)
        rows.append(row)
        edges.extend({'source': ids[c], 'target': ids[q], 'multiplicity': n}
                     for c, n in Counter(q.kids).items())
    return {'nodes': rows, 'edges': edges, 'roots': [ids[q] for q in roots]}, ids


def layered_layout(graph):
    """Barycentric layout with dummy vertices on edges that cross layers."""
    rows = graph['nodes']
    depth = {}
    for row in rows:
        depth[row['id']] = 1 + max((depth[c] for c in row['children']), default=-1)
    parents = defaultdict(list)
    for edge in graph['edges']:
        parents[edge['source']].append(edge['target'])
    # Constants enter immediately before the first operation that uses them.
    for row in rows:
        if row['kind'] == 'CONST':
            depth[row['id']] = min(depth[p] for p in parents[row['id']])-1
    layers = defaultdict(list)
    for node, rank in depth.items():
        layers[rank].append(node)
    predecessors, successors, paths = defaultdict(list), defaultdict(list), []
    for index, edge in enumerate(graph['edges']):
        a, b = edge['source'], edge['target']
        path = [a]
        for rank in range(depth[a]+1, depth[b]):
            dummy = f'e{index}_{rank}'
            layers[rank].append(dummy)
            path.append(dummy)
        path.append(b)
        for u, v in zip(path, path[1:]):
            successors[u].append(v)
            predecessors[v].append(u)
        paths.append(path)
    last = max(layers)
    position = {}
    def update():
        for rank, layer in layers.items():
            for j, v in enumerate(layer):
                position[v] = ((j+.5)/len(layer), rank)
    update()
    for iteration in range(16):
        forward = iteration % 2 == 0
        ranks = range(1,last+1) if forward else range(last-1,-1,-1)
        adjacent = predecessors if forward else successors
        for rank in ranks:
            layers[rank].sort(key=lambda v: np.mean([position[u][0] for u in adjacent[v]])
                              if adjacent[v] else position[v][0])
            update()
    # Dummy positions keep long edges away from actual operation boxes.
    return position, paths, last


def node_label(row):
    kind = row['kind']
    if kind == 'VAR':
        labels = {'site_arkansas':'Arkansas', 'site_texas':'Texas',
                  'neonatal_health_index':'Neonatal\nhealth index'}
        return labels.get(row['feature'], row['feature'].replace('_',' ')) + '\n' + rf'$x_{{{row["index"]+1}}}$'
    if kind == 'CONST':
        return f'{float(Fraction(row["coefficient"])):.6f}'
    if kind == 'DIL':
        return r'$\times\,' + f'{float(Fraction(row["coefficient"])):.6f}' + '$'
    return {'NEG':r'$1-v$', 'OSUM':r'$\oplus$', 'OPROD':r'$\odot$'}[kind]


def draw_graph(ax, graph, *, detail, highlighted=None):
    pos, paths, depth = layered_layout(graph)
    ax.set(xlim=(-.04,1.04), ylim=(depth+.7,-.75))
    ax.axis('off')
    if detail:
        width, height = .145, .47
    else:
        width, height = .008, .08
    def boundary(point, toward, w, h):
        p, t = np.array(point,float), np.array(toward,float)
        dx,dy=t-p
        scale=min(w/(2*abs(dx)) if dx else np.inf, h/(2*abs(dy)) if dy else np.inf)
        return tuple(p+scale*(t-p))
    for edge, path in zip(graph['edges'], paths):
        pts = [pos[v] for v in path]
        arow,brow=graph['nodes'][edge['source']],graph['nodes'][edge['target']]
        ah= .90 if detail and arow.get('feature')=='neonatal_health_index' else .63 if detail and arow['kind']=='VAR' else height
        bh= .90 if detail and brow.get('feature')=='neonatal_health_index' else .63 if detail and brow['kind']=='VAR' else height
        pts[0]=boundary(pts[0],pts[1],width,ah)
        pts[-1]=boundary(pts[-1],pts[-2],width,bh)
        if len(pts)>2:
            ax.plot(*zip(*pts[:-1]),color='#777777' if detail else '#BBBBBB',
                    lw=.65 if detail else .35,zorder=1)
        ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',
            mutation_scale=7 if detail else 3,lw=.65 if detail else .35,
            color='#777777' if detail else '#BBBBBB',shrinkA=0,shrinkB=0,zorder=1))
        if edge['multiplicity']>1:
            midpoint=np.mean(np.array(pts),axis=0)
            ax.text(*midpoint,str(edge['multiplicity']),fontsize=7,color=INK)
    for row in graph['nodes']:
        i=row['id'];x,y=pos[i]
        if not detail:
            color=ORANGE if i==highlighted else BLUE if i in graph['roots'] else '#777777'
            ax.scatter(x,y,s=24 if i==highlighted else 8 if i in graph['roots'] else 4,
                       facecolors='white' if i==highlighted else color,edgecolors=color,
                       linewidths=.9 if i==highlighted else .3,zorder=3)
            continue
        h=.90 if row.get('feature')=='neonatal_health_index' else .63 if row['kind']=='VAR' else height
        color=BLUE if i==graph['roots'][0] else ORANGE if i==graph['roots'][1] else GRAY
        fill='#F1F1F1' if row['kind']=='VAR' else 'white'
        ax.add_patch(FancyBboxPatch((x-width/2,y-h/2),width,h,boxstyle='round,pad=0.005,rounding_size=0.025',
                     fc=fill,ec=color,lw=1 if i in graph['roots'] else .65,zorder=2))
        ax.text(x,y,node_label(row),ha='center',va='center',fontsize=8.3,
                linespacing=1.05,color=INK,zorder=3)
        if i in graph['roots']:
            label = r'$\bar f_{1,0}(x)$  control' if i==graph['roots'][0] else r'$\bar f_{1,1}(x)$  treated'
            ax.text(x,y+.48,label,ha='center',va='top',color=color,fontsize=8.5)
    return pos


def main():
    record=read(CERTIFICATE)
    verified=verify(record)
    saved=read(record['source'])
    fold=record['folds'][0]
    original=saved['folds'][0]['program']
    before=[norm(from_dict(original[k])) for k in ('control_formula','treated_formula')]
    after=[from_dict(fold[k]) for k in ('control','treated')]
    assert size(*before)==fold['before']==111 and size(*after)==fold['after']==20
    assert Fraction(fold['bound'])==0
    source,source_ids=serialize_pair(before,record['feature_names'])
    retained,_=serialize_pair(after,record['feature_names'])
    deletion=fold['deletions'][0]
    target=from_dict(deletion['branch'])
    assert target in source_ids
    assert Fraction(deletion['control_sensitivity'])==Fraction(deletion['treated_sensitivity'])!=0
    assert Fraction(fold['control_scale'])==Fraction(fold['treated_scale'])
    # Every displayed edge is an exact archived parent-child relation.
    for graph in (source,retained):
        assert len(graph['nodes'])==len({r['id'] for r in graph['nodes']})
        assert sum(e['multiplicity'] for e in graph['edges'])==sum(len(r['children']) for r in graph['nodes'])
    style()
    fig=plt.figure(figsize=(5.5,6.85))
    fig.text(.02,.985,'A  Before contrast pruning: 111 nodes',fontsize=10,weight='bold',va='top')
    ax=fig.add_axes([.03,.735,.94,.22])
    draw_graph(ax,source,detail=False,highlighted=source_ids[target])
    fig.text(.02,.708,'Red ring: first certified deletion, '+r'$0.583403\,x_{14}$ (firstborn).',fontsize=8.5)
    fig.text(.02,.688,'Its control and treated sensitivities are equal and nonzero.',fontsize=8.5)
    fig.text(.02,.646,'B  Complete retained two-arm DAG: 20 nodes',fontsize=10,weight='bold')
    ax=fig.add_axes([.01,.13,.98,.49])
    draw_graph(ax,retained,detail=True)
    fig.text(.02,.085,r'$d_1(x)=\bar f_{1,1}(x)-\bar f_{1,0}(x)$; certified contrast error $=0$',fontsize=9)
    fig.text(.02,.057,r'$\hat\tau(x)=\frac{1}{3}\sum_{r=1}^{3}s_r d_r(x)+\Delta(x)$; six-term $\Delta$ retained.',fontsize=9)
    fig.text(.02,.024,'Other folds: 98 to 20 and 107 to 2 nodes. Graph counts exclude the correction.',fontsize=8.5)
    save(fig,'fig_extracted_dag')
    audit={'schema':'extracted-dag-figure-v1','variant':record['variant'],'seed':record['seed'],
        'displayed_fold':1,'certificate':CERTIFICATE.as_posix(),'certificate_sha256':digest(CERTIFICATE),
        'source_program':record['source'],'source_program_sha256':digest(record['source']),
        'generator':'paper/reproducibility/extracted_dag_figure.py','generator_sha256':digest(__file__),
        'style':'paper/reproducibility/figure_style.py','style_sha256':digest('paper/reproducibility/figure_style.py'),
        'figure':'paper/figures/fig_extracted_dag.pdf','figure_sha256':digest('paper/figures/fig_extracted_dag.pdf'),
        'verified_deletions_all_folds':verified,'before':source,'after':retained,
        'highlighted_deletion':deletion,'highlighted_source_node':source_ids[target],
        'domain':record['domain'],'exact_contrast_error_bound':'0',
        'display_rounding':'Six decimal places; exact rational coefficients are retained in the node tables and source certificate.',
        'count_scope':'Distinct base nodes within the union of the two arms of fold 1. Scale, subtraction, ensemble averaging, and correction are outside these counts.',
        'generation':'Every node and edge comes from the normalized archived source or the verified retained DAG. No subgraphs are collapsed.'}
    Path('paper/extracted_dag_figure.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(f'Verified {verified} deletions across three folds; drew {len(source["nodes"])} and {len(retained["nodes"])} nodes.')


if __name__=='__main__':
    main()
