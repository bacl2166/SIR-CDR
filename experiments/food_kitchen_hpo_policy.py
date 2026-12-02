"""Finite validation policy. Never receives baseline or test metrics."""
import math
import statistics

SEEDS = (42, 43, 44)
METRICS = ('NDCG@5', 'NDCG@10', 'HR@5', 'HR@10')


def candidates():
    return [dict(id=f'c{i:02}', overrides=o) for i, o in enumerate((
        {}, {'learning_rate': 5e-5}, {'learning_rate': 2e-4},
        {'retrieval_temperature': .05}, {'retrieval_temperature': .2},
        {'generation_loss_weight': .5}, {'cpf_weight': .03},
        {'learning_rate': 5e-5, 'retrieval_temperature': .05,
         'generation_loss_weight': .5, 'cpf_weight': .03}))]


def values(m):
    aliases = ('N@5', 'N@10', 'R@5', 'R@10')
    v = [float(m[k] if k in m else m[a]) for k, a in zip(METRICS, aliases)]
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in v):
        raise ValueError('Invalid validation metric')
    return v


def metric_key(m):
    n5, n10, h5, h10 = values(m)
    return ((n5+n10)/2, (h5+h10)/2, n10)


def dominates(m, control):
    return all(a >= b for a, b in zip(values(m), values(control)))


def ranked(rows, control):
    return sorted(rows, key=lambda r: (
        -int(dominates(r['metrics'], control)),
        *(-x for x in metric_key(r['metrics'])), r['candidate']))


def choose(rows, control):
    if not rows:
        raise ValueError('No candidates')
    return ranked(rows, control)[0]


def screen_jobs():
    return [dict(candidate=c['id'], seed=42) for c in candidates()[1:]]


def confirmation_jobs(ids):
    valid = {c['id'] for c in candidates()[1:]}
    if len(ids) != 2 or len(set(ids)) != 2 or not set(ids) <= valid:
        raise ValueError('Two distinct new finalists required')
    return [dict(candidate=c, seed=s) for c in ids for s in (43, 44)]


def finalists(rows):
    control = next(r['metrics'] for r in rows if r['candidate'] == 'c00')
    return [r['candidate'] for r in ranked(rows, control) if r['candidate'] != 'c00'][:2]


def choose_final(records, ids):
    confirmation_jobs(ids)
    summaries = []
    for c in ['c00', *ids]:
        rows = [r for r in records if r['candidate'] == c]
        if len(rows) != 3 or {r['seed'] for r in rows} != set(SEEDS):
            raise ValueError('Every finalist/control requires all three seeds')
        columns = list(zip(*(values(r['metrics']) for r in rows)))
        summaries.append(dict(candidate=c, metrics=dict(zip(METRICS, map(statistics.mean, columns))),
                              std=dict(zip(METRICS, map(statistics.stdev, columns)))))
    winner = choose(summaries, summaries[0]['metrics'])
    return dict(selected=winner['candidate'], validation_summaries=summaries,
                control_retained=winner['candidate'] == 'c00')
