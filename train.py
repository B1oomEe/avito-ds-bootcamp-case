import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from features import build_features
from lexical import lexical
from metric import dcg, ndcg10
from relative import extra

KEY_COLUMNS = ['search_id', 'item_id']
ID_TYPES = {column: str for column in KEY_COLUMNS}


def read_data(path):
    data = pd.read_csv(path, dtype=ID_TYPES)
    if data[KEY_COLUMNS].isna().any().any() or data.duplicated(KEY_COLUMNS).any():
        raise ValueError(f'В {path} есть пропуски или дубликаты в ключах')
    if not data['search_id'].is_monotonic_increasing:
        data = data.sort_values('search_id', kind='stable', ignore_index=True)
    return data


def read_train(path):
    train = read_data(path)
    searches = train.groupby('search_id', sort=False)
    if searches['day'].nunique().max() != 1:
        raise ValueError('Для одной выдачи указаны разные дни')
    active = searches['target'].transform('max') > 0
    return train.loc[active].reset_index(drop=True)


def labels(data):
    search_ids = pd.factorize(data['search_id'])[0]
    ideal = dcg(data, data['target'])
    return data['target'].to_numpy() / ideal[search_ids]


def prepare_features(data, variant):
    features = build_features(data)
    if variant == 'text':
        features = pd.concat([features, lexical(data)], axis=1)
    return features


def lightgbm_scores(train_features, eval_features, target, train_groups, eval_groups):
    def expand(features, groups):
        return pd.concat([features, extra(features, groups)], axis=1)

    dataset = lgb.Dataset(
        expand(train_features, train_groups), label=target, group=np.bincount(train_groups)
    )
    params = dict(
        objective='xentropy',
        learning_rate=0.055,
        num_leaves=15,
        min_data_in_leaf=200,
        lambda_l2=3,
        feature_fraction=0.75,
        bagging_fraction=0.9,
        bagging_freq=1,
        max_bin=100,
        force_col_wise=True,
        verbosity=-1,
        num_threads=6,
        seed=42,
    )
    model = lgb.train(params, dataset, num_boost_round=180)
    return model.predict(expand(eval_features, eval_groups), raw_score=True, num_threads=6)


def predict(train, train_features, evaluation, eval_features, variant):
    params = dict(
        learning_rate=0.1,
        depth=6,
        l2_leaf_reg=4,
        random_seed=42,
        thread_count=8,
        border_count=128,
        verbose=100,
        allow_writing_files=False,
    )
    target = labels(train)
    iterations = 150 if variant == 'text' else 250
    classifier = CatBoostClassifier(loss_function='CrossEntropy', iterations=iterations, **params)
    classifier.fit(Pool(train_features, target))
    logits = classifier.predict(eval_features, prediction_type='RawFormulaVal')

    search_ids = pd.factorize(train['search_id'])[0]
    if variant == 'text':
        eval_ids = pd.factorize(evaluation['search_id'])[0]
        second = lightgbm_scores(train_features, eval_features, target, search_ids, eval_ids)
        second_name = 'LightGBM'
    else:
        ranker = CatBoostRanker(loss_function='QuerySoftMax', iterations=150, **params)
        ranker.fit(Pool(train_features, target, group_id=search_ids))
        second = ranker.predict(eval_features)
        second_name = 'QuerySoftMax'

    if 'target' in evaluation:
        print(f'CatBoostClassifier NDCG@10: {ndcg10(evaluation, logits):.8f}')
        print(f'{second_name} NDCG@10: {ndcg10(evaluation, second):.8f}')
    return (logits + second) / 2


def validate(train, features, variant):
    train_mask = train['day'] < 3
    validation = train.loc[~train_mask]
    print(f'pctr NDCG@10: {ndcg10(validation, validation["pctr"]):.8f}')
    scores = predict(
        train.loc[train_mask],
        features.loc[train_mask],
        validation,
        features.loc[~train_mask],
        variant,
    )
    print(f'Ансамбль NDCG@10: {ndcg10(validation, scores):.8f}')


def make_submission(data, predictions, sample):
    scored = data[KEY_COLUMNS].assign(score=predictions)
    result = sample[KEY_COLUMNS].merge(scored, on=KEY_COLUMNS, how='left', validate='one_to_one')
    if len(result) != len(data) or not np.isfinite(result['score']).all():
        raise ValueError('Проверьте соответствие пар в шаблоне и тесте, а также значения score')
    return result


def main():
    parser = argparse.ArgumentParser(description='Ранжирование объявлений в поиске')
    parser.add_argument('mode', choices=['validate', 'submit'])
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--variant', choices=['original', 'text'], default='original')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    train = read_train(args.data / 'train.csv.gz')
    print(f'Выдач с действиями: {train["search_id"].nunique()}, показов: {len(train)}')
    features = prepare_features(train, args.variant)
    if args.mode == 'validate':
        validate(train, features, args.variant)
        return

    test = read_data(args.data / 'test.csv.gz')
    test_features = prepare_features(test, args.variant).loc[:, features.columns]
    scores = predict(train, features, test, test_features, args.variant)
    sample = pd.read_csv(args.data / 'sample_submission.csv', dtype=ID_TYPES)
    submission = make_submission(test, scores, sample)
    if args.output is None:
        name = 'submission-text.csv' if args.variant == 'text' else 'submission.csv'
        args.output = Path('output') / name
    args.output.parent.mkdir(exist_ok=True, parents=True)
    submission.to_csv(args.output, index=False)
    print(f'{args.output}: {len(submission)} строк')


if __name__ == '__main__':
    main()
