import numpy as np
import pandas as pd


def dcg(data, score):
    scores = np.asarray(score, dtype=float)
    if scores.shape != (len(data),) or not np.isfinite(scores).all():
        raise ValueError('Для каждого объявления нужен один конечный числовой прогноз')

    search_ids = pd.factorize(data['search_id'])[0]
    item_ids = data['item_id'].astype(str).to_numpy()
    order = np.lexsort((item_ids, -scores, search_ids))

    sizes = np.bincount(search_ids)
    offsets = sizes.cumsum() - sizes
    positions = np.arange(len(data)) - np.repeat(offsets, sizes) + 1
    in_top = positions <= 10
    top_rows = order[in_top]
    gains = data['target'].to_numpy()[top_rows] / np.log2(positions[in_top] + 1)
    return np.bincount(search_ids[top_rows], weights=gains, minlength=len(sizes))


def ndcg10(data, score):
    ideal = dcg(data, data['target'])
    active = ideal > 0
    if not active.any():
        raise ValueError('Нет выдач с открытиями или контактами')
    actual = dcg(data, score)
    return (actual[active] / ideal[active]).mean()
