"""Check the dated master list against both outlines and the planner, without a run."""
from collections import Counter
import csv
import re


def same(label, wanted, found):
    if wanted != found:
        missing = sorted(set(wanted) - set(found))
        new = sorted(set(found) - set(wanted))
        raise ValueError(f'{label} changed. Missing {missing[:3]}. New {new[:3]}.')


def decision_index(areas, results):
    """A missing question should be visible even if its section is still present."""
    from experiments.papers import plan

    topics = {
        'searches': 'reduced budgets stopping fast full',
        'paper2': ('c03 c16 c17 c19 c21 c24 s03 opig_scaffold_hybrid opig_shared_vectors_census '
                   'opig_shared_vectors_remedy opig_blueprint_transfer opig_cgr_comparison meta'),
        'paper3': 's02 s05 s10 hybrid_metric_scores hybrid_metric_recovery n43 n44 n45',
        'cliffs': 'f45 cliff_sets cliff_aware_cleanup cliff_classifier_sweep',
        'pretraining': 'objectives',
        'datasets': 'f41 intake',
    }
    same('Question sections', set(topics), set(areas))
    for name, keys in topics.items():
        same(f'Questions for {name}', set(keys.split()), set(areas[name][1]))
    for topic, paper in [('paper2', 2), ('paper3', 3), ('cliffs', 3)]:
        for key in areas[topic][1]:
            if key == 'cliff_classifier_sweep':
                if key not in plan.MOLECULEACE_CHECKS or key in results:
                    raise ValueError(f'Check the separate MoleculeACE comparison {key}')
            elif key != 'f45' and results.get(key, (None,))[0] != paper:
                raise ValueError(f'Check the assigned paper for {key}')


def outline(root, number):
    text = (root / f'PAPER_{number}_OUTLINE.md').read_text(encoding='utf-8')
    after = text.split('\n## Experiments to run\n', 1)[1]
    if number == 2:
        section = after.split('\n## ', 1)[0]
        names = set(re.findall(r'\b(?:[cs]\d\d|opig_[a-z0-9_]+|meta_learner_own_hybrids)\b', section))
        if 'meta_learner_own_hybrids' in names:
            names.remove('meta_learner_own_hybrids')
            names.add('meta')
        return names
    section = after.split('\n## Open questions', 1)[0]
    names = set(re.findall(r'\b(?:[sn]\d\d|opig_[a-z0-9_]+|hybrid_metric_[a-z_]+)\b', section))
    names.update(re.findall(r'`([a-z]+_[a-z_]+)`', section))
    # The outline describes recovery in words alongside hybrid_metric_scores.
    if 'the two metrics measured with noise injected' in section:
        names.add('hybrid_metric_recovery')
    return names


def dataset_briefs(text, folder=None):
    """A dataset can have a prompt or a link to its saved Step 2 tables."""
    guide = re.search(r'^\| Chat \| Dataset prompts \|\n((?:\|.*(?:\n|$))+)', text, re.M)
    links = re.findall(r'\[([^\]\n]+)\]\(([^)]+)\)', guide[1]) if guide else []
    destinations = dict(links)
    prompts = []
    for section in re.split(r'^## ', text, flags=re.M)[1:]:
        name, _, content = section.partition('\n')
        if re.match(r'```text[ \t]*\n', content.lstrip()):
            prompts.append(name)
            continue
        if name not in destinations:
            continue
        tables = re.findall(r'\[[^]]+\]\(([\w.-]+_step2\.md)\)', content)
        if tables != [destinations[name]]:
            raise ValueError(f'Check the saved Step 2 tables for {name}')
        if folder is not None and not (folder / tables[0]).is_file():
            raise ValueError(f'Missing Step 2 tables for {name}')
        prompts.append(name)
    if guide:
        same('New datasets in the chat guide', set(destinations), set(prompts))
        if len(links) != len(destinations) or len(prompts) != len(set(prompts)):
            raise ValueError('Repeated dataset in the chat guide')
    return [name.removeprefix('UCR ') for name in prompts]


def documents(root, results, tasks, intake, paper_results):
    conditional = {'opig_generator_scoring_swap', 'opig_trastuzumab_enrichment'}
    text = (root / 'PAPERS_LEDGER_REVIEW/results.md').read_text(encoding='utf-8')
    for key in conditional:
        if f'`{key}`' not in text:
            raise ValueError(f'Check the conditional study {key}')
    for number, titles in [(2, paper_results.PAPER2), (3, paper_results.PAPER3)]:
        keys = {k for k, v in results.items() if v[0] == number}
        same(f'Paper {number} checklist', keys, set(titles))
        same(f'Paper {number} outline', keys | (conditional if number == 2 else set()),
             outline(root, number))
    folder = root / 'PAPER2_DATASETS'
    briefs = dataset_briefs((folder / 'step2.md').read_text(encoding='utf-8'), folder)
    same('New datasets', set(briefs), {name for name, _, _ in intake})
    if len(briefs) != len(intake) or len(set(path for _, path, _ in intake)) != len(briefs):
        raise ValueError('Check for repeated or missing dataset briefs')
    for name, path, detail in intake:
        if not (folder / f'{path}.md').is_file() or not detail.strip():
            raise ValueError(f'Missing brief or outstanding checks for {name}')
    for name, item in tasks.items():
        for number in (2, 3):
            for key in item[f'paper{number}']:
                if results[key][0] != number:
                    raise ValueError(f'Check {name} {key} in tasks.tsv')


def feature_budgets(tasks):
    """Check the dated budget history against the Mac code. Never configure a search."""
    from experiments.complexity import c33_budget_overfitting as c33
    from experiments.papers import metric_source, paper2, search_inputs

    general = [10, 25, 50, 100, 250, 500, 1000, 2000]
    knn = general[:-2]
    for task, record in tasks.items():
        for space in ('full', 'fast'):
            grid, distance = search_inputs.expected_grid(task, space)
            if grid['budgets'] != general or distance['budgets'] != knn:
                raise ValueError(f'Review the main budgets for {task} in {space}. '
                                 f"General {grid['budgets']}, kNN {distance['budgets']}.")
            if Counter(grid['models']) != Counter(record['models']):
                raise ValueError(f'Review the downstream models for {task} in {space}')
        if ('c33' not in record['paper2']
                or paper2.comparison_folds(task, 'c33', 5) != list(range(record['c33_folds']))):
            raise ValueError(f'Review C33 coverage for {task}')
    if (tuple(c33.C33_SHIPPED_EXTRA_BUDGETS) != (4000, 8000)
            or tuple(c33.C33_SHIPPED_INTERPOLATION_RATIOS) != (0.5, 0.75, 1, 1.25, 1.5, 2)):
        raise ValueError('Review the fixed and training sample budgets for C33')
    if metric_source.budgets() != general[:-1] or metric_source.budgets(distance=True) != knn:
        raise ValueError('Review the Paper 3 budgets for comparing similarity metrics')


def expected(tasks):
    """Describe the reference plan independently of the current planning code."""
    comparisons = {'opig_moleculeace_cliff_check'}
    for name, task in tasks.items():
        yield name, 'reps', 'reps'
        for i in range(5):
            yield name, 'search_pruned', f'search_f{i}'
            yield name, 'search_fast', f'search_f{i}'
            for method in ('full', 'reduced'):
                for model in task['models']:
                    yield name, f'{method}_check', f'{method}__{model}__f{i}'
            if task['pretraining'] == 'yes':
                for step in ('pretraining_searches', 'search_reps_excluded'):
                    yield name, step, f'search_f{i}'
                for objective in ('chembl_activity', 'rdkit_descriptors',
                                  'rdkit_functional_groups', 'hidden_features'):
                    yield name, 'pretraining', f'{objective}__f{i}'
        for key in task['paper2']:
            if key == 'meta':
                for i in range(5):
                    yield name, 'paper2', f'meta_f{i}'
            else:
                yield name, 'paper2', key
        for key in task['paper3']:
            if not re.fullmatch(r'n\d\d', key):
                yield name, 'paper3', key
                continue
            for step in ('paper3', 'paper3_noise_rest'):
                for condition in task['conditions']:
                    yield name, step, f'{key}__{condition}'
                if key == 'n46':
                    yield name, step, key
        comparisons.update(task['comparisons'])
    for key in comparisons:
        kind = 'opig' if key.startswith('opig_') else 'cross'
        yield f'{kind}:{key}', 'paper3', key


def compare(tasks, results, planned, paper_results, main_augmentation):
    actual = [(task, step['name'], key)
              for task, entry in planned.items() for step in entry['stages'] for key in step['units']]
    if len(actual) != len(set(actual)):
        raise ValueError('Repeated calculation in the plan')
    same('Planned calculations', set(expected(tasks)), set(actual))
    counts = Counter(paper_results._group(step, key) for _, step, key in actual)
    for key, (paper, _, _, count, _) in results.items():
        if counts[f'paper{paper}', key] != count:
            raise ValueError(f'Check {key} in results.md. The plan has {counts[f"paper{paper}", key]} calculations.')
    for name, entry in planned.items():
        if name not in tasks:
            key = entry['dataset']
            wanted = {task for task, item in tasks.items() if key in item['comparisons']}
            same(f'Tasks for {key}', wanted, set(entry['datasets']))
    from experiments.papers.augmentation import views_for
    for name, item in tasks.items():
        if item['donors'] != main_augmentation.donors(name):
            raise ValueError(f'Check the donors and their order for {name}')
        overlap = set(item['donors']).intersection(views_for(name)['general'])
        if overlap:
            raise ValueError(f'Review the C22 shuffles for {name}. Original and added features '
                             f'now name the same view: {sorted(overlap)}')
    return Counter(step for _, step, _ in actual)


def analysis_plans(tasks, results):
    """Check what the two analyses will look for, including repeated noise calculations."""
    from analysis.paper2 import run as second
    from analysis.paper3 import catalog, run as third

    wanted = {entry for entry in expected(tasks)
              if entry[1] in {'paper2', 'paper3', 'paper3_noise_rest'}}
    found = [(task, 'paper2', key) for task, key in second.planned({})]
    found.extend(third.planned({}))
    repeated = [key for key, count in Counter(found).items() if count > 1]
    if repeated:
        raise ValueError(f'Repeated calculation in the analysis plan. Check {repeated[:3]}')
    same('Paper 2 and 3 analysis plans', wanted, set(found))

    def names(number):
        return {key for key, info in results.items() if info[0] == number}

    same('Paper 2 analysis functions', names(2), set(second.READERS))
    required = {('c01', 'c02'), ('c02', 'c09'), ('c02', 'c17'), ('c02', 'c09', 'c17')}
    same('Paper 2 joint analysis', required, set(second.JOINS))
    for key, reader in [*second.READERS.items(), *second.JOINS.items()]:
        if not callable(reader):
            raise ValueError(f'Check the Paper 2 analysis function for {key}')
    extra = {'n44_cutoff_sweep', 'n44_variant_cleanups'}
    same('Additional N44 analysis', extra, set(third.EXTRA))
    same('Paper 3 analysis list', names(3) | extra, set(third.NAMES))
    sources = {name for section in catalog.SECTIONS for name in section.sources.split()}
    same('Paper 3 analysis sections', names(3) | extra, sources)
    return len(wanted)


def augmented_plan(tasks):
    """Check a private plan, through the same planner and search readers used at dispatch."""
    from experiments.papers import ledger, main_augmentation as aug, plan

    settings = ledger.default_settings('cache', None)
    settings['experiments_search'] = 'pruned'
    settings['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    original = {(ds, step, key) for ds, step, key in expected(tasks) if ds in tasks}
    extra = set()
    actual = []
    for task, item in tasks.items():
        row = plan.build_row(task, settings=settings)
        if row['dataset'] != task:
            raise ValueError(f'Changed prediction task in the augmented plan for {task}')
        actual.extend((task, step['name'], key) for step in row['stages'] for key in step['units'])
        additions = ['capped', 'uncapped'] if item['donors'] else []
        for fold in range(5):
            for method in ('none', *additions):
                key = f'search_f{fold}'
                if method != 'none':
                    key += '__' + method
                    extra.add((task, 'search_pruned', key))
                if aug.parse(settings, task, 'search_pruned', key) != (fold, method):
                    raise ValueError(f'Wrong Pruned fold or augmentation method for {task} {key}')
        # Reduced comparisons and the searches inside the papers must agree.
        uses = [{'comparison': True}, {}]
        if item['paper3']:
            uses.append({'paper3': True})
        for use in uses:
            request = ledger.reduction_request(settings, row, **use)
            if (request['datasets'] != [task] or request['folds'] != list(range(5))
                    or request.get('augmentation', {}) != ({task: additions} if additions else {})):
                raise ValueError(f'Check the Reduced search inputs for {task} with {use}')
    if len(actual) != len(set(actual)):
        raise ValueError('Repeated calculation in the augmented plan')
    same('Augmented plan', original | extra, set(actual))
    from experiments.papers import master_run
    full = list(master_run.reference(tasks))
    if len(full) != len(set(full)):
        raise ValueError('Repeated calculation in the reference for the saved plan')
    same('Reference for the saved plan', set(expected(tasks)) | extra, set(full))
    return len(extra)


def transfers(path, pairs):
    """Check the directed list against the Mac evidence without opening sample files."""
    with path.open(encoding='utf-8', newline='') as stream:
        records = list(csv.DictReader(stream, delimiter='\t'))
    if len(records) != len(pairs):
        raise ValueError('Check the length of the transfer list')
    reasons = Counter()
    sizes = {}
    for candidate, record in zip(pairs, records):
        a, b = candidate.source, candidate.target
        s, t, shared = (int(record[k]) for k in
                        ('source_samples', 'target_samples', 'shared_distinct_samples'))
        if ((a, b) != (record['source'], record['target'])
                or sizes.setdefault(a, s) != s or sizes.setdefault(b, t) != t
                or min(s, t) < 1 or not 0 <= shared <= min(s, t)
                or record['common_models'] != ','.join(candidate.models)
                or int(record['common_views']) != len(candidate.shared_views)):
            raise ValueError(f'Check transfer inputs for {a} to {b}')
        if shared:
            why = 'Shared samples'
        elif s < t:
            why = 'Source smaller'
        elif s == t:
            raise ValueError(f'Check equal sample counts for {a} to {b}')
        elif candidate.transfer_only:
            why = 'QM9 property outside main run'
        else:
            why = 'Check feature identities'
            learned = {'graph_kernel', 'esm2_entropy_top20'} & set(candidate.shared_views)
            matched, missing = int(record['matched_widths']), int(record['unverified_headers'])
            if (record['training_views'] != (','.join(sorted(learned)) or 'none')
                    or min(matched, missing) < 0
                    or len(learned) + matched + missing != len(candidate.shared_views)):
                raise ValueError(f'Check shared views for {a} to {b}')
        if record['first_check'] != why:
            raise ValueError(f'Check transfer from {a} to {b}. {why}')
        reasons[why] += 1
    return reasons


def check(root, results, tasks, intake):
    from experiments.papers import blueprint_pairs, main_augmentation, paper_results, plan
    documents(root, results, tasks, intake, paper_results)
    same('Paper 2 tasks', set(tasks), set(plan.PAPER2_DATASETS))
    same('Paper 3 tasks', {t for t in tasks if tasks[t]['paper3']}, set(plan.PAPER3_DATASETS))
    same('Noise review', {'herg_ki', 'qm9', 'logd', 'caco2'}, set(plan.CHECKPOINT))
    feature_budgets(tasks)
    counts = compare(tasks, results, plan.build_rows(), paper_results, main_augmentation)
    matched = analysis_plans(tasks, results)
    added = augmented_plan(tasks)
    reasons = transfers(root / 'PAPERS_LEDGER_REVIEW/transfer.tsv', blueprint_pairs.check())
    print('Mac plan and checklist agree. No ARC settings or saved results checked.')
    for number in (2, 3):
        keys = [k for k, v in results.items() if v[0] == number]
        missing = [k for k in keys if not results[k][3]]
        print(f'Paper {number} · {len(keys)} comparisons · {counts[f"paper{number}"]} planned calculations')
        for key in missing:
            print(f'  No calculations planned for {key} · {results[key][1]}')
    print(f'{counts["paper3_noise_rest"]} later noise calculations tracked separately.')
    print(f'Both analysis plans matched all {matched:,} calculations for the two papers.')
    print(f'Pruned · {counts["search_pruned"]} original + {added} capped and uncapped'
          f' = {counts["search_pruned"] + added} searches. Reduced inputs checked.')
    print(f'{len(tasks)} existing tasks checked, including models, folds, donors and pretraining.')
    print('General search through 2,000 features, kNN through 500. '
          'C33 adds 4,000, 8,000 and budgets based on training samples.')
    print(f'{sum(reasons.values())} transfer directions matched the reviewed list. Sample overlap was not recalculated.')
    print(f'{len(intake)} new dataset briefs matched. New sweeps remain on hold.')
