"""Train and audit two effort classifiers solely on synthetic SCM samples."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean, stdev
import sys

SECTION = Path(__file__).resolve().parents[1]
ROOT = SECTION.parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from effort_predictor.common import digest, load_config, write_json, write_jsonl
from effort_predictor.dataset import ROLES, check_disjoint
from effort_predictor.features import NUMERIC
from effort_predictor.grading import band_for_hours
from effort_predictor.metrics import classification_metrics
from scm_simulation import (
    STATIC_FEATURES, SYSTEMS, VERSION, intervene, observed_features, sample, static_learner_row, workload,
)


DAG_INPUTS = {
    'development': ('business_logic_change_count', 'ui_change_count', 'reporting_item_count',
                    'data_exchange_item_count', 'data_paths_count_observed', 'technical_interface_count',
                    'technical_interface_state', 'new_permission_state',
                    'reuse_level', 'system_coupling_level', 'release_constraint_level'),
    'testing': ('business_rule_count', 'ui_change_count', 'reporting_item_count', 'products_count',
                'data_paths_count_observed', 'technical_interface_count', 'technical_interface_state',
                'state_change_state',
                'system_coupling_level', 'release_constraint_level', 'test_environment_availability',
                'automated_regression_state'),
}


def make_partition(seed, name, count, systems, seen, config, mechanism='reference'):
    random = Random(seed)
    rows, draws = [], []
    rejected = 0
    while len(rows) < count:
        draw = sample(random, random.choice(systems))
        features = observed_features(draw)
        static_learner_row(features)
        fingerprint = digest(features)
        if fingerprint in seen:
            rejected += 1
            if rejected > count * 10:
                raise ValueError('Requested sample count exceeds the unique observed feature capacity.')
            continue
        seen.add(fingerprint)
        index = f'SIM-{seed}-{name}-{len(rows) + 1:05d}'
        dev, test = workload(draw, mechanism=mechanism)
        rows.append({'requirement_id': index, 'family_id': index, 'split': name,
                     'content_fingerprint': fingerprint, 'source_kind': 'synthetic_scm',
                     'label_kind': 'synthetic', 'extraction_quality': 'simulated', 'label_quality': 'simulated',
                     'development_hours': dev, 'testing_hours': test,
                     'development_band': band_for_hours(dev, config), 'testing_band': band_for_hours(test, config),
                     'features': features})
        draws.append(draw)
    return rows, draws, rejected


def categorical_matrix(rows, columns):
    return [[features[column] for column in columns] for features in
            (static_learner_row(row['features']) for row in rows)]


def targets(rows, role):
    return [row[f'{role}_band'] for row in rows]


def summarize(truth, probabilities, names):
    metrics = classification_metrics(truth, [max(p, key=p.get) for p in probabilities], probabilities, names)
    support = Counter(truth)
    metrics['class_support'] = {name: support[name] for name in names}
    return metrics


def predict_probabilities(model, matrix, names):
    records = []
    for row in model.predict_proba(matrix):
        observed = dict(zip(model.classes_, map(float, row)))
        records.append({name: observed.get(name, 0.0) for name in names})
    return records


def fit_and_evaluate(train, validation, scenarios, config, output, iterations, seed):
    from catboost import CatBoostClassifier
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = [band['name'] for band in config['bands']]
    evaluations = {name: {} for name in scenarios}
    counters = {}
    (output / 'weights').mkdir(parents=True)
    for role in ROLES:
        train_y = targets(train, role)
        validation_y = targets(validation, role)
        if len(set(train_y)) < 2:
            raise ValueError(f'Too few training classes for {role}.')
        if set(validation_y) - set(train_y):
            raise ValueError(f'Validation contains unseen classes for {role}. Use a larger split.')
        counters[role] = {'train_support': dict(Counter(train_y)), 'validation_support': dict(Counter(validation_y))}
        fitted = {}
        counters[role]['best_iterations'] = {}
        for name, columns in (('catboost', STATIC_FEATURES), ('catboost_dag_subset', DAG_INPUTS[role])):
            model = CatBoostClassifier(iterations=iterations, depth=5, learning_rate=.075,
                                       loss_function='MultiClass', random_seed=seed, thread_count=2,
                                       allow_writing_files=False, verbose=False)
            model.fit(categorical_matrix(train, columns), train_y,
                      cat_features=[i for i, column in enumerate(columns) if column not in NUMERIC],
                      eval_set=(categorical_matrix(validation, columns), validation_y),
                      use_best_model=True, early_stopping_rounds=25)
            model.save_model(str(output / 'weights' / f'{role}_{name}.cbm'))
            fitted[name] = (model, columns)
            counters[role]['best_iterations'][name] = int(model.tree_count_)
        baseline = make_pipeline(DictVectorizer(), StandardScaler(with_mean=False),
                                 LogisticRegression(max_iter=1200, random_state=seed))
        baseline.fit([static_learner_row(row['features']) for row in train], train_y)
        majority = Counter(train_y).most_common(1)[0][0]
        majority_prob = {name: float(name == majority) for name in names}
        for scenario, rows in scenarios.items():
            truth = targets(rows, role)
            evaluations[scenario][role] = {
                name: summarize(truth, predict_probabilities(model, categorical_matrix(rows, columns), names), names)
                for name, (model, columns) in fitted.items()
            }
            evaluations[scenario][role].update({
                'logistic': summarize(truth, predict_probabilities(
                    baseline, [static_learner_row(r['features']) for r in rows], names), names),
                'majority': summarize(truth, [majority_prob] * len(truth), names),
            })
    return evaluations, counters


def intervention_diagnostics(draws, config):
    results = {}
    for node in ('extra_interface', 'worse_test_environment', 'lower_documentation'):
        changes = {role: [] for role in ROLES}
        band_changes = dict.fromkeys(ROLES, 0)
        changed_observations = 0
        for draw in draws:
            if draw.work_kind == 'documentation' or (node == 'extra_interface' and not draw.paths):
                continue
            if node == 'worse_test_environment' and draw.system.environment == 2:
                continue
            if node == 'lower_documentation' and draw.coverage <= .3:
                continue
            alternative = intervene(draw, node)
            changed_observations += observed_features(draw) != observed_features(alternative)
            for role, before, after in zip(ROLES, workload(draw), workload(alternative)):
                changes[role].append(after - before)
                band_changes[role] += band_for_hours(before, config) != band_for_hours(after, config)
        count = len(changes['development'])
        if not count:
            raise ValueError(f'No eligible pairs for {node}.')
        results[node] = {'pair_count': count, 'changed_feature_rows': changed_observations,
                         'average_delta_hours': {role: mean(values) for role, values in changes.items()},
                         'negative_delta_count': {role: sum(value < 0 for value in values) for role, values in changes.items()},
                         'changed_bands': band_changes}
    assert results['extra_interface']['average_delta_hours']['development'] > 0
    assert results['worse_test_environment']['average_delta_hours']['testing'] > 0
    assert results['worse_test_environment']['average_delta_hours']['development'] == 0
    assert all(v == 0 for v in results['lower_documentation']['average_delta_hours'].values())
    assert all(v == 0 for entry in results.values() for v in entry['negative_delta_count'].values())
    return results


def seed_run(args, seed, output, config):
    seen = set()
    sizes = {'train': args.train, 'validation': args.validation, 'test_id': args.test,
             'test_unseen_system': args.test, 'test_mechanism_shift': args.test}
    partitions, samples, rejected = {}, {}, {}
    for offset, (name, count) in enumerate(sizes.items()):
        systems = SYSTEMS[4:] if name == 'test_unseen_system' else SYSTEMS[:4]
        mechanism = 'high_review' if name == 'test_mechanism_shift' else 'reference'
        partitions[name], samples[name], rejected[name] = make_partition(
            37 * seed + offset, name, count, systems, seen, config, mechanism)
    train, validation = partitions['train'], partitions['validation']
    tests = {name: rows for name, rows in partitions.items() if name.startswith('test_')}
    check_disjoint(train, validation, [row for rows in tests.values() for row in rows])
    assert len(seen) == sum(sizes.values())
    assert {r['features']['primary_system_id'] for r in train}.isdisjoint(
        r['features']['primary_system_id'] for r in tests['test_unseen_system'])
    for name, rows in partitions.items():
        write_jsonl(output / 'splits' / f'{name}.jsonl', rows)
    report = {'seed': seed, 'sizes': sizes, 'rejected_duplicate_feature_rows': rejected}
    if args.sample_only:
        return report
    # Paired measurement-only stress uses the same held-out requests and hours.
    tests['test_low_documentation_paired'] = [
        {**row, 'features': observed_features(intervene(draw, 'lower_documentation'))}
        for row, draw in zip(tests['test_id'], samples['test_id'])]
    write_jsonl(output / 'diagnostics' / 'test_low_documentation_paired.jsonl', tests['test_low_documentation_paired'])
    reports, training = fit_and_evaluate(train, validation, tests, config, output, args.iterations, seed)
    diagnostics = intervention_diagnostics(samples['test_id'], config)
    report.update({'training': training, 'metrics': reports, 'paired_interventions': diagnostics})
    write_json(output / 'metrics.json', report)
    return report


def report_results(output, runs):
    fields = ('macro_f1_observed_union', 'mean_absolute_band_distance', 'severe_underestimate_rate_ge2')
    averaged = {}
    lines = ['# 静态 SCM 双分类模拟实验', '',
             f'每行从静态 DAG 抽样一份需求，包含 {len(STATIC_FEATURES)} 个特征和两个角色的工时标签。', '',
             f"随机种子 {', '.join(str(r['seed']) for r in runs)}。每个种子的样本量为 {runs[0]['sizes']}。", '',
             '| 测试场景 | 角色 | 模型 | Macro-F1 ↑ | 平均档位距离 ↓ | 严重低估率 ↓ |',
             '| --- | --- | --- | ---: | ---: | ---: |']
    for scenario, scores in runs[0]['metrics'].items():
        averaged[scenario] = {}
        for role, models in scores.items():
            averaged[scenario][role] = {}
            for model in models:
                stats = {}
                for key in fields:
                    values = [run['metrics'][scenario][role][model][key] for run in runs]
                    stats[key] = {'mean': mean(values), 'seed_sd': stdev(values) if len(values) > 1 else None}
                averaged[scenario][role][model] = stats
                f1, distance, underestimate = (stats[key]['mean'] for key in fields)
                lines.append(f'| {scenario} | {role} | {model} | {f1:.3f} | {distance:.3f} | {underestimate:.2%} |')
    lines += ['', '## 同一需求的成对干预', '',
              '| 干预 | 平均开发变化（人时） | 平均测试变化（人时） | 每个种子的配对数 |',
              '| --- | ---: | ---: | --- |']
    for node in runs[0]['paired_interventions']:
        entries = [run['paired_interventions'][node] for run in runs]
        dev = mean(e['average_delta_hours']['development'] for e in entries)
        test = mean(e['average_delta_hours']['testing'] for e in entries)
        counts = ', '.join(str(entry['pair_count']) for entry in entries)
        lines.append(f'| {node} | {dev:+.3f} | {test:+.3f} | {counts} |')
    lines += ['', '成对干预固定样本的外生噪声。这些差值描述模拟方程的反应。各档支持数、召回、混淆矩阵、Brier 和 Log Loss 见逐种子的 `metrics.json`。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(output / 'experiment.json', {'simulation_only': True, 'generator_version': VERSION,
               'seeds': [run['seed'] for run in runs], 'scenarios': list(averaged), 'mean_metrics': averaged,
               'feature_names': list(STATIC_FEATURES), 'dag_subset_features': DAG_INPUTS, 'sizes_per_seed': runs[0]['sizes'],
               'model_selection_data': 'validation only', 'weight_format_note': 'Independent CatBoost .cbm files, not production model bundles.',
               'metrics_files': [f"seed_{run['seed']}/metrics.json" for run in runs]})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Destination directory for this dataset or experiment')
    parser.add_argument('--seeds', type=int, nargs='+', default=[41, 42, 43])
    parser.add_argument('--train', type=int, default=1600)
    parser.add_argument('--validation', type=int, default=400)
    parser.add_argument('--test', type=int, default=500, help='Rows per independent test scenario')
    parser.add_argument('--iterations', type=int, default=220)
    parser.add_argument('--sample-only', action='store_true', help='Export static dataset partitions without training')
    args = parser.parse_args()
    if args.output is None:
        args.output = SECTION / ('data/samples' if args.sample_only else 'outputs/run')
    if min(args.train, args.validation, args.test, args.iterations) <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Sample counts and iterations must be positive. Each seed must be distinct.')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory is nonempty. Choose a new versioned directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    config = load_config()
    runs = []
    for seed in args.seeds:
        action = 'Sampling' if args.sample_only else 'Sampling, training and evaluating'
        print(f'{action} seed {seed}', flush=True)
        runs.append(seed_run(args, seed, args.output / f'seed_{seed}', config))
    write_json(args.output / 'dataset.json', {
        'generator_version': VERSION, 'sampling_unit': 'one requirement per DAG draw',
        'simulation_only': True, 'feature_columns': list(STATIC_FEATURES), 'labels': {
            'development': ['development_hours', 'development_band'],
            'testing': ['testing_hours', 'testing_band'],
        }, 'seeds': [{'seed': r['seed'], 'sizes': r['sizes'],
                       'rejected_duplicate_feature_rows': r['rejected_duplicate_feature_rows']} for r in runs],
    })
    if args.sample_only:
        print(args.output / 'dataset.json')
        return
    report_results(args.output, runs)
    print(args.output / 'report.md')


if __name__ == '__main__':
    main()
