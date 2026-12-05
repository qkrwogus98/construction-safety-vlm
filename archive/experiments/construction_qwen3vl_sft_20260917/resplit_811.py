"""Deterministic constrained resplit; never change examples or original datasets."""
import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import time

from PIL import Image
from common import log, sha, read_rows, write_rows, write_json

SPLITS = ('train', 'validation', 'test')


class UnionFind:
    """Join every leakage link transitively into indivisible components."""
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        """Find the representative with path compression."""
        while item != self.parent[item]:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, left, right):
        """Union deterministically by smallest representative."""
        a, b = sorted((self.find(left), self.find(right)))
        self.parent[b] = a


def pair_key(row):
    """Conservatively pair matching capture IDs after replacing only the N/Y marker."""
    raw = row['metadata']['raw_data_id']
    if len(re.findall(r'_[NY]-\d{2}_', raw)) != 1:
        raise ValueError(f'Unexpected capture naming: {raw}')
    return re.sub(r'_[NY]-(\d{2})_', r'_PAIR-\1_', raw)


def hash_image(row):
    """Verify source bytes and hash stored raster (no EXIF transpose), like the SFT loader."""
    data = Path(row['image']).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != row['image_sha256']:
        raise ValueError(f"Image changed since source audit: {row['id']}")
    with Image.open(io.BytesIO(data)) as image:
        if image.size != (row['width'], row['height']):
            raise ValueError('Source image size changed')
        values = list(image.convert('L').resize((9, 8), Image.Resampling.LANCZOS).getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(values[y * 9 + x] > values[y * 9 + x + 1])
    return dict(id=row['id'], image_sha256=digest, dhash64=f'{value:016x}')


def near_edges(hashes, threshold=4):
    """Return all pairs within Hamming radius with an exact BK-tree metric search."""
    # Each node holds a hash, all indices with that exact hash, and distance children.
    nodes, edges = [], []
    for index, value in enumerate(hashes):
        if not nodes:
            nodes.append([value, [index], {}])
            continue
        pending = [0]
        while pending:
            node_index = pending.pop()
            key, indices, children = nodes[node_index]
            distance = (value ^ key).bit_count()
            if distance <= threshold:
                edges.extend((other, index, distance) for other in indices)
            pending.extend(child for d, child in children.items()
                           if distance - threshold <= d <= distance + threshold)
        node_index = 0
        while True:
            key, indices, children = nodes[node_index]
            distance = (value ^ key).bit_count()
            if distance == 0:
                indices.append(index)
                break
            if distance in children:
                node_index = children[distance]
            else:
                children[distance] = len(nodes)
                nodes.append([value, [index], {}])
                break
    return edges


def components(rows, hash_rows, threshold):
    """Group clips, N/Y capture counterparts, exact bytes and perceptual neighbors."""
    uf = UnionFind(len(rows))
    for key in (lambda r: r['metadata']['raw_data_id'], pair_key, lambda r: r['image_sha256']):
        seen = {}
        for index, row in enumerate(rows):
            value = key(row)
            if value in seen:
                uf.join(seen[value], index)
            else:
                seen[value] = index
    edges = near_edges([int(h['dhash64'], 16) for h in hash_rows], threshold)
    for left, right, _ in edges:
        uf.join(left, right)
    groups = collections.defaultdict(list)
    for index in range(len(rows)):
        groups[uf.find(index)].append(index)
    return list(groups.values()), edges


def allocate(rows, groups, seed, limit):
    """Solve integer split sizes and full coverage; minimize per-scenario count imbalance."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    scenarios = sorted({r['scenario'] for r in rows})
    expected = sorted(f'{state}-{number:02d}' for state in 'NY' for number in range(1, 51))
    if scenarios != expected:
        raise ValueError('Source does not contain the expected 100 N/Y scenario IDs')
    totals = collections.Counter(r['scenario'] for r in rows)
    counts = [collections.Counter(rows[i]['scenario'] for i in group) for group in groups]
    availability = {s: sum(s in c for c in counts) for s in scenarios}
    if min(availability.values()) < 3:
        raise ValueError(f'Full coverage infeasible after leakage grouping: {availability}')
    total = len(rows)
    valid = round(total / 10)
    targets = [total - 2 * valid, valid, valid]
    variables = len(groups) * 3
    n = variables + len(scenarios) * 3
    cost = np.zeros(n)
    # Main objective: sum absolute deviations from each label's 80/10/10 target.
    cost[variables:] = 1.0
    # Seeded negligible tie-break, smaller than any meaningful integer deviation.
    for g, group in enumerate(groups):
        for split in range(3):
            digest = hashlib.sha256(f'{seed}:{rows[group[0]]["id"]}:{split}'.encode()).digest()
            cost[g * 3 + split] = int.from_bytes(digest[:4], 'big') / 2**32 * 1e-7 / len(groups)
    rr, cc, vv, lower, upper = [], [], [], [], []

    def constrain(terms, low, high):
        """Append one sparse linear constraint to the solver matrix."""
        j = len(lower)
        for column, value in terms:
            rr.append(j); cc.append(column); vv.append(float(value))
        lower.append(low); upper.append(high)

    for g in range(len(groups)):
        constrain([(g * 3 + s, 1) for s in range(3)], 1, 1)
    for s in range(3):
        constrain([(g * 3 + s, len(group)) for g, group in enumerate(groups)], targets[s], targets[s])
    for index, scenario in enumerate(scenarios):
        for s, ratio in enumerate((.8, .1, .1)):
            terms = [(g * 3 + s, c[scenario]) for g, c in enumerate(counts) if c[scenario]]
            constrain(terms, 1, np.inf)
            deviation = variables + index * 3 + s
            target = totals[scenario] * ratio
            constrain(terms + [(deviation, -1)], -np.inf, target)
            constrain(terms + [(deviation, 1)], target, np.inf)
    bounds_upper = np.full(n, np.inf)
    bounds_upper[:variables] = 1
    integrality = np.zeros(n)
    integrality[:variables] = 1
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), n)).tocsc()
    log('integer_allocation_start',components=len(groups),targets=targets,min_groups_per_label=min(availability.values()))
    result = milp(cost, integrality=integrality, bounds=Bounds(np.zeros(n), bounds_upper),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={'time_limit': limit, 'mip_rel_gap': 0.001, 'presolve': True})
    if result.x is None:
        raise RuntimeError(f'No feasible allocation: {result.message}')
    selected = np.rint(result.x[:variables]).reshape(-1, 3)
    if not np.all(selected.sum(axis=1) == 1):
        raise AssertionError('Nonintegral solver result')
    assignment = {}
    for g, group in enumerate(groups):
        for index in group:
            assignment[index] = SPLITS[int(selected[g].argmax())]
    stats = dict(status=int(result.status),message=result.message,objective=float(result.fun),
                 mip_gap=float(result.mip_gap),targets=dict(zip(SPLITS,targets)),
                 independent_components_per_scenario=availability,
                 optimality_required=False, note='Coverage, sizes and leakage are hard constraints; label proportionality is a soft objective.')
    return assignment, stats


def audit(rows, groups, edges, assignment, targets):
    """Independently reject count, coverage, preservation and grouping violations."""
    splits = {s: [r for i,r in enumerate(rows) if assignment[i] == s] for s in SPLITS}
    assert {s: len(v) for s,v in splits.items()} == targets
    assert all(len({r['scenario'] for r in v}) == 100 for v in splits.values())
    assert all(len({assignment[i] for i in group}) == 1 for group in groups)
    assert all(assignment[a] == assignment[b] for a,b,_ in edges)
    cross = {}
    for name,key in [('raw_data_id', lambda r:r['metadata']['raw_data_id']),
                     ('ny_capture_pair',pair_key), ('image_sha256',lambda r:r['image_sha256'])]:
        membership = collections.defaultdict(set)
        for i,row in enumerate(rows):
            membership[key(row)].add(assignment[i])
        cross[name] = sum(len(v) > 1 for v in membership.values())
    assert not any(cross.values())
    sites = {s: {r['metadata']['location_id'] for r in v} for s,v in splits.items()}
    report = dict(counts={s:len(v) for s,v in splits.items()},
                  assessments={s:dict(collections.Counter(r['assessment'] for r in v)) for s,v in splits.items()},
                  scenarios={s:dict(sorted(collections.Counter(r['scenario'] for r in v).items())) for s,v in splits.items()},
                  base_scenario_coverage={s:len({r['scenario'][2:] for r in v}) for s,v in splits.items()},
                  ny_scenario_coverage={s:len({r['scenario'] for r in v}) for s,v in splits.items()},
                  leakage_crossings=cross, dhash_near_pairs=len(edges),dhash_near_pairs_crossing=0,
                  site_overlap={f'{a}/{b}':len(sites[a]&sites[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]},
                  site_counts={s:len(v) for s,v in sites.items()},site_holdout=False)
    return splits, report


def main():
    """Audit all image bytes, publish a separate version, and preserve old split provenance."""
    p = argparse.ArgumentParser()
    p.add_argument('--source',required=True); p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20260917)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--dhash-threshold',type=int,default=4)
    p.add_argument('--solver-seconds',type=int,default=180)
    args=p.parse_args()
    source,out=Path(args.source).resolve(),Path(args.out).resolve()
    if out.exists():
        raise ValueError('Destination already exists; use a new version')
    started=time.time()
    log('resplit_start',source=str(source),out=str(out),seed=args.seed)
    parent=json.loads((source/'manifest.json').read_text())
    rows,previous=[],{}
    for s in SPLITS:
        assert sha(source/f'{s}.jsonl') == parent['export_sha256'][s]
        for row in read_rows(source/f'{s}.jsonl'):
            if row['id'] in previous:
                raise ValueError('Duplicate sample ID across source files')
            previous[row['id']]=s; rows.append(row)
    rows.sort(key=lambda r:r['id'])
    if sha(source/'contract.json') != parent['contract_sha256']:
        raise ValueError('Source contract hash mismatch')
    for row in rows:
        if row['coordinate_space']!='normalized_1000_xyxy' or row['object_coordinate_space']!='original_pixels_xyxy':
            raise ValueError('Unexpected coordinate contract')
    work=out.with_name(out.name+'.building')
    work.mkdir(exist_ok=False)
    hashes=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,value in enumerate(pool.map(hash_image,rows,chunksize=16),1):
            hashes.append(value)
            if i%500==0 or i==len(rows):
                log('image_hash_progress',done=i,total=len(rows))
    write_rows(work/'image_hashes.jsonl',hashes)
    groups,edges=components(rows,hashes,args.dhash_threshold)
    log('components_complete',groups=len(groups),largest=max(map(len,groups)),near_pairs=len(edges))
    write_json(work/'group_indices.json',groups)
    assignment,solver=allocate(rows,groups,args.seed,args.solver_seconds)
    split_rows,report=audit(rows,groups,edges,assignment,solver['targets'])
    # Repeat allocation and audit using identical inputs to test membership reproducibility.
    repeated,solver_repeat=allocate(rows,groups,args.seed,args.solver_seconds)
    if assignment != repeated:
        raise AssertionError('Solver replay was not deterministic; no dataset published')
    report.update(seed=args.seed,ratio_requested=[8,1,1],components=len(groups),largest_component=max(map(len,groups)),
                  dhash_threshold=args.dhash_threshold,dhash_definition='64-bit grayscale 9x8 LANCZOS horizontal difference; stored pixels, no EXIF transpose',
                  ny_pair_definition='raw_data_id with _N-NN_ or _Y-NN_ replaced by _PAIR-NN_; filename proxy, not a manual semantic match',
                  limitations=['No site holdout.','Perceptual hash catches only its defined near-duplicate class; it does not prove all semantic duplicates are absent.',
                               'N/Y capture linkage follows filenames; unrecorded correspondence across different capture IDs is not guaranteed.'],
                  all_images_sha256_reverified=True,all_row_content_preserved=True,source_files_preserved=True,
                  deterministic_membership_replay=True,solver=solver,solver_replay=solver_repeat,
                  prior_split_transition={a:{b:sum(previous[r['id']]==a for r in split_rows[b]) for b in SPLITS} for a in SPLITS})
    group_ids={i:hashlib.sha256('\n'.join(rows[j]['id'] for j in group).encode()).hexdigest() for group in groups for i in group}
    write_rows(work/'assignments.jsonl',[dict(id=r['id'],split=assignment[i],previous_split=previous[r['id']],
                                            component=group_ids[i],raw_data_id=r['metadata']['raw_data_id'],ny_pair_key=pair_key(r)) for i,r in enumerate(rows)])
    write_rows(work/'near_duplicate_edges.jsonl',[dict(left=rows[a]['id'],right=rows[b]['id'],hamming=d) for a,b,d in edges])
    for s,values in split_rows.items():
        write_rows(work/f'{s}.jsonl',values)
        if read_rows(work/f'{s}.jsonl') != values:
            raise AssertionError('Roundtrip row preservation failed')
    for name in ('contract.json','COMMON_PROMPT.txt'):
        shutil.copyfile(source/name,work/name)
    write_json(work/'split_audit.json',report)
    manifest=dict(seed=args.seed,split_version='construction-grouped-811-normalized1000-v3',
                  parent_dir=str(source),parent_manifest_sha256=sha(source/'manifest.json'),
                  source_sha256=parent.get('source_sha256',{}),
                  export_sha256={s:sha(work/f'{s}.jsonl') for s in SPLITS},
                  contract_sha256=sha(work/'contract.json'),counts=report['counts'],scenarios=report['scenarios'],
                  group_field='connected components: raw_data_id + ny_capture_pair + exact_sha256 + dhash64<=4',
                  test_site_holdout=False,validation_site_holdout=False,
                  reference_scope=parent.get('reference_scope'),coordinate_space='normalized_1000_xyxy',
                  assignment_sha256=sha(work/'assignments.jsonl'),audit_sha256=sha(work/'split_audit.json'),
                  splitter_sha256=sha(__file__),ratio=[8,1,1])
    write_json(work/'manifest.json',manifest)
    for s in SPLITS:
        assert sha(source/f'{s}.jsonl')==parent['export_sha256'][s]
    work.rename(out)
    log('resplit_complete',counts=report['counts'],coverage=report['ny_scenario_coverage'],elapsed_seconds=time.time()-started)


if __name__=='__main__':
    main()
