import numpy as np
import pandas as pd


def extra(x, group):
    r = {}
    for name, values in [
        ('budget', x.budget_distance),
        ('user_cat', x.user_logcat_views_7d),
        ('cat_recency', x.user_logcat_hours_since_view),
        ('text', x.token_set),
        ('partial', x.partial),
        ('numbers', x.numbers_matched),
        ('user_category_price', x.user_logcat_median_view_price_7d),
    ]:
        grouped = values.groupby(group, sort=False)
        r[name + '_center'] = values - grouped.transform('mean')
        r[name + '_percent'] = grouped.rank(pct=True)

    budget = x.budget_distance.groupby(group)
    r['budget_min'] = budget.transform('min')
    r['budget_extra'] = x.budget_distance - r['budget_min']
    r['budget_near'] = x.budget_distance.abs() < 0.3
    r['seen_share'] = x.user_item_views_7d / (1 + x.user_logcat_views_7d)
    r['age_hours_mod'] = x.item_age_days.mod(1) * 24
    r['age_hrs'] = np.minimum(150, x.item_age_days * 24) - x.user_logcat_hours_since_view

    price = np.log1p(x.price)
    r['logp'] = price
    r['price_error'] = x.price_delta.abs()
    r['price_abs_z'] = x.price_z.abs()
    r['price_mod'] = x.price.mod(1000)
    r['price_mod100'] = x.price.mod(100)
    r['round_price'] = x.price.mod(10) == 0
    r['price_min'] = price - price.groupby(group).transform('min')
    r['price_max'] = price - price.groupby(group).transform('max')
    r['price_spread'] = x.price_delta / x.price_std.replace(0, np.nan)
    r['user_distance_gain'] = x.budget_distance.abs() - x.price_delta.abs()
    r['pctr_vs_med'] = x.pctr_delta / (x.pctr - x.pctr_delta + 1e-5)
    for name in ['pctr', 'price', 'item_age_days', 'query_coverage']:
        r[name + '_percentile'] = x[name + '_rank'] / x.size_search
        r[name + '_from_last'] = x.size_search - x[name + '_rank']
    r['cat_missing'] = x.user_logcat_views_7d.eq(0).astype(float)
    r['category_vs_query'] = x.price_vs_user_logcat_median_7d - x.price_delta
    r['budget_z'] = r['budget_center'] / budget.transform('std').replace(0, np.nan)
    r['dominance'] = x.pctr_z - x.price_z
    r['value'] = x.pctr_z - x.budget_distance.clip(upper=4)
    r['pctr_up'] = x.pctr.groupby(group).transform('max') / (x.pctr + 1e-5)
    r['title_ratio'] = x.title_length / (x.query_length + 1)
    return pd.DataFrame(r, index=x.index).astype('float32')
