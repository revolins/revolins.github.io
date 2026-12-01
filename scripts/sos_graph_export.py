#!/usr/bin/env python3
"""Export the SOS interaction graph as per-era co-mention networks for the blog viewer.

Reads the frozen parquet build of the Secretary of State interaction graph and writes one
small JS data file per era (All, then each Secretary) for assets/sos-graph/index.html.

Nodes are the people (Wikidata-resolved only) and countries most often named in the era's
remarks, plus the Secretary who delivered them. Two entities are linked when the same remark
names both; the weight is the number of such remarks. Each node keeps its k strongest links
(by cosine-normalised weight, so hubs do not take every slot), and each Secretary is linked
to the entities they mention most.

Usage:
    python scripts/sos_graph_export.py
    python scripts/sos_graph_export.py --graph-dir /path/to/full_v10 --top-n 150 --k 8
"""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

DEFAULT_GRAPH_DIR = Path('/egr/research-dselab/revolins/SOS/graph_work/full_v10')
DEFAULT_OUT = Path(__file__).resolve().parent.parent / 'assets' / 'sos-graph' / 'data'

# Chronological; the key names the data file.
SECRETARIES = ['Albright', 'Powell', 'Rice', 'Clinton', 'Kerry', 'Tillerson', 'Pompeo', 'Blinken', 'Rubio']
SEC_NAMES = {
    'Christopher': 'Warren Christopher', 'Albright': 'Madeleine Albright', 'Powell': 'Colin Powell',
    'Rice': 'Condoleezza Rice', 'Clinton': 'Hillary Clinton', 'Kerry': 'John Kerry',
    'Tillerson': 'Rex Tillerson', 'Pompeo': 'Mike Pompeo', 'Blinken': 'Antony Blinken', 'Rubio': 'Marco Rubio',
}
ROLE_LABELS = {
    'head_of_state_or_government': 'Head of state or government', 'foreign_minister': 'Foreign minister',
    'other_minister': 'Minister', 'diplomat': 'Diplomat', 'us_legislator': 'U.S. legislator',
    'us_executive_official': 'U.S. executive official', 'politician_other': 'Politician',
    'journalist': 'Journalist', 'military': 'Military', 'intl_org_official': 'International organization official',
    'militant_or_insurgent': 'Militant or insurgent', 'other': None,
}


def node_type(node_id):
    prefix = node_id.split(':', 1)[0]
    return {'sec': 'secretary', 'wd': 'person'}.get(prefix, 'country')


def load(graph_dir, keep_usa):
    remarks = pd.read_parquet(graph_dir / 'nodes_remark.parquet', columns=['node_id', 'secretary', 'date'])
    remarks = remarks.rename(columns={'node_id': 'remark'})

    mp = pd.read_parquet(graph_dir / 'edges_mentions_person.parquet', columns=['src', 'dst'])
    # str: nodes are unresolved surface forms (variant spellings, NER junk); leave them out.
    mp = mp[mp.dst.str.startswith(('wd:', 'sec:'))]
    mc = pd.read_parquet(graph_dir / 'edges_mentions_country.parquet', columns=['src', 'dst'])
    if not keep_usa:
        mc = mc[mc.dst != 'iso:USA']
    mentions = pd.concat([mp, mc]).drop_duplicates().rename(columns={'src': 'remark', 'dst': 'entity'})
    mentions = mentions.merge(remarks, on='remark', how='inner')

    people = pd.read_parquet(graph_dir / 'nodes_person.parquet', columns=['node_id', 'name', 'description', 'role_coarse'])
    countries = pd.read_parquet(graph_dir / 'nodes_country.parquet', columns=['node_id', 'name'])
    info = {}
    for r in people.itertuples(index=False):
        info[r.node_id] = {
            'label': r.name,
            'description': r.description if isinstance(r.description, str) else None,
            'role': ROLE_LABELS.get(r.role_coarse) if isinstance(r.role_coarse, str) else None,
        }
    for r in countries.itertuples(index=False):
        info[r.node_id] = {'label': r.name}
    for surname, full in SEC_NAMES.items():
        info[f'sec:{surname}'] = {'label': full, 'role': 'U.S. Secretary of State'}
    return remarks, mentions, info


def backbone(counts, M, k, min_weight):
    """Co-mention pairs kept when among the k strongest (cosine) links of either endpoint."""
    C = sparse.triu((M.T @ M).tocsr(), k=1).tocoo()
    keep = C.data >= min_weight
    i, j, w = C.row[keep], C.col[keep], C.data[keep]
    cos = w / np.sqrt(counts[i] * counts[j])

    best = {}
    for e in np.lexsort((i, j, -cos)):  # strongest first, ties broken by index
        for n in (i[e], j[e]):
            if len(best.setdefault(n, [])) < k:
                best[n].append(e)
    kept = sorted({e for es in best.values() for e in es})
    return [(int(i[e]), int(j[e]), int(w[e]), float(cos[e])) for e in kept]


def build_era(mentions, remarks, speakers, top_n, k, min_weight, sec_k, info):
    counts = mentions.groupby('entity').remark.nunique().reset_index(name='n')
    counts = counts.sort_values(['n', 'entity'], ascending=[False, True]).head(top_n)
    ents = counts.entity.tolist()
    n_by_ent = dict(zip(counts.entity, counts.n))
    idx = {e: c for c, e in enumerate(ents)}

    sub = mentions[mentions.entity.isin(idx)]
    rcodes, _ = pd.factorize(sub.remark)
    M = sparse.csr_matrix((np.ones(len(sub)), (rcodes, sub.entity.map(idx).to_numpy())),
                          shape=(rcodes.max() + 1, len(ents)))
    pairs = backbone(counts.n.to_numpy(dtype=float), M, k, min_weight)

    G = nx.Graph()
    G.add_weighted_edges_from((ents[a], ents[b], cos) for a, b, _, cos in pairs)
    with np.errstate(invalid='ignore', divide='ignore'):  # linlog divides 0/0 on the diagonal
        pos = nx.forceatlas2_layout(G, weight='weight', max_iter=600, scaling_ratio=2.0, gravity=1.0,
                                    linlog=True, seed=0)

    edges = [{'s': ents[a], 't': ents[b], 'w': w, 'kind': 'co'} for a, b, w, _ in pairs]

    # A Secretary the layout did not place sits at the weighted centroid of the entities they name most.
    delivered = remarks.groupby('secretary').remark.nunique()
    for sec in speakers:
        sid = f'sec:{sec}'
        linked = set(G[sid]) if sid in G else set()  # already joined by a co-mention edge
        own = sub[(sub.secretary == sec) & (sub.entity != sid) & sub.entity.isin(G.nodes)
                  & ~sub.entity.isin(linked)]
        top = own.groupby('entity').remark.nunique().reset_index(name='w')
        top = top.sort_values(['w', 'entity'], ascending=[False, True]).head(sec_k)
        if top.empty:
            continue
        xy = np.array([pos[e] for e in top.entity])
        wts = top.w.to_numpy(dtype=float)
        if sid not in pos:
            pos[sid] = (xy * wts[:, None]).sum(0) / wts.sum()
        edges += [{'s': sid, 't': e, 'w': int(w), 'kind': 'sec'} for e, w in zip(top.entity, top.w)]

    degree = {}
    for e in edges:
        degree[e['s']] = degree.get(e['s'], 0) + 1
        degree[e['t']] = degree.get(e['t'], 0) + 1

    xy = np.array(list(pos.values()))
    center = xy.mean(0)
    scale = np.abs(xy - center).max() or 1.0
    nodes = []
    for nid in sorted(degree):
        x, y = (np.asarray(pos[nid]) - center) / scale
        node = {'id': nid, 'type': node_type(nid), 'x': round(float(x), 4), 'y': round(float(y), 4),
                'remarks': int(n_by_ent.get(nid, 0)), 'degree': degree[nid]}
        node.update({key: v for key, v in info.get(nid, {'label': nid.split(':', 1)[1]}).items() if v})
        if nid.startswith('sec:') and nid[4:] in speakers:
            node['delivered'] = int(delivered.get(nid[4:], 0))
        nodes.append(node)
    return nodes, edges


def write_js(path, key, payload):
    body = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    path.write_text(f'window.SOS_GRAPH=window.SOS_GRAPH||{{}};window.SOS_GRAPH[{json.dumps(key)}]={body};\n',
                    encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--graph-dir', type=Path, default=DEFAULT_GRAPH_DIR)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--top-n', type=int, default=150, help='entities per Secretary era')
    ap.add_argument('--top-n-all', type=int, default=250, help='entities in the All view')
    ap.add_argument('--k', type=int, default=8, help='strongest co-mention links kept per node')
    ap.add_argument('--min-weight', type=int, default=3, help='minimum shared remarks for a link')
    ap.add_argument('--sec-k', type=int, default=40, help='links from each Secretary to the entities they name most')
    ap.add_argument('--keep-usa', action='store_true', help='keep the United States (named in ~91%% of remarks)')
    args = ap.parse_args()

    remarks, mentions, info = load(args.graph_dir, args.keep_usa)
    build = args.graph_dir.name
    args.out.mkdir(parents=True, exist_ok=True)

    eras = [('all', 'All Secretaries', SECRETARIES, args.top_n_all)]
    eras += [(s.lower(), SEC_NAMES[s], [s], args.top_n) for s in SECRETARIES]
    manifest = []
    for key, label, speakers, top_n in eras:
        era_remarks = remarks[remarks.secretary.isin(speakers)]
        nodes, edges = build_era(mentions[mentions.secretary.isin(speakers)], era_remarks, speakers,
                                 top_n, args.k, args.min_weight, args.sec_k, info)
        meta = {
            'key': key, 'label': label, 'build': build,
            'start': era_remarks.date.min(), 'end': era_remarks.date.max(), 'remarks': len(era_remarks),
            'top_n': top_n, 'k': args.k, 'min_weight': args.min_weight, 'sec_k': args.sec_k,
            'usa_omitted': not args.keep_usa,
        }
        path = args.out / f'{key}.js'
        write_js(path, key, {'meta': meta, 'nodes': nodes, 'edges': edges})
        manifest.append({k: meta[k] for k in ('key', 'label', 'start', 'end', 'remarks')})
        print(f'{key:10s} {len(nodes):4d} nodes {len(edges):5d} edges {path.stat().st_size / 1024:7.1f} KB')

    (args.out / 'eras.js').write_text(
        f'window.SOS_GRAPH_ERAS={json.dumps(manifest, separators=(",", ":"))};\n', encoding='utf-8')


if __name__ == '__main__':
    main()
