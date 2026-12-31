"""Check saved inputs and predictions before comparing Crop, LSST, BEANS and RoBo6 fits.

Read each fit once per report. A later fit may be needed to compare an
addition with the same inputs on their own, in either publication order.
"""
import hashlib
import os
import re
from zipfile import BadZipFile

from . import model_sweep as sweep, sweep_inventory as inventory, sweep_pairs


class Measurements:
    def __init__(self, root, task, settings, fits):
        self.root, self.task = root, task
        self.settings, self.fits = settings, fits
        self.views = self.values = None
        self.identities = {}
        self.conflicts = {}
        # Preserve the earlier explicit LSST archive, direct adapter tests and
        # isolated fits. Their outputs cannot establish coverage of a new sweep.
        reviewed = (bool(fits) and sweep.SMOKE not in settings
                    and (inventory.PIN in settings or 'open' in settings))
        self.crop = reviewed and task in sweep.crop_sweep.ADAPTERS
        self.robo6 = reviewed and task in sweep.robo6_sweep.ADAPTERS
        self.beans = reviewed and task in sweep.BEANS
        self.crop_pairs = {}
        self.review = self.crop or self.robo6 or self.beans or (
            reviewed and task in sweep.lsst_step2_sweep.ADAPTERS
            and sweep._fit_adapter(task, settings[sweep.STEP][task]) is sweep.lsst_step2_sweep.ADAPTERS[task])

    def check(self, result):
        if not self.review:
            return
        try:
            if self.views is None:
                record = inventory.reviewed_task(self.root, self.settings, self.task, self.fits)
                self.views = record if self.robo6 or self.beans else record['views']
            if self.beans:
                from . import sweep_beans
                return sweep_beans.read(self, result)
            if self.crop:
                return self._check_crop(result)
            if self.robo6:
                return self._check_robo6(result)
            return self._check_lsst(result)
        except (ValueError, OSError, EOFError, BadZipFile, RuntimeError, ImportError, AttributeError, KeyError,
                IndexError, TypeError, ArithmeticError) as exc:
            # Missing evidence for an existing score must stay distinct from
            # a missing score. Keep the attempt and its files available.
            raise ValueError(f"Check the published {self.task} fit {result['unit']}. {exc}") from exc

    def finish(self):
        """Verify the same release and weights at the end of each RoBo6 report."""
        if self.robo6 and self.values is not None:
            try:
                self.values.finish()
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                raise ValueError(f'Check RoBo6 inputs after reading the saved fits. {exc}') from exc

    def report_conflicts(self):
        """A changed release invalidates all verified results from this report."""
        try:
            self.finish()
        except ValueError as exc:
            for key in self.fits:
                self.conflicts.setdefault(key, str(exc))
        return self.conflicts

    def _check_robo6(self, result):
        from . import robo6_fit, robo6_inventory

        if self.values is None:
            self.values = robo6_fit._InputVerification()
        key = result['unit']
        spec = self.fits[key]
        folder = sweep.result_file(self.root, self.task, key).parent / 'evidence' / key
        expected, notes = robo6_fit._completed(folder, self.task, spec, verification=self.values)
        if sweep._json(result) != sweep._json(expected):
            raise ValueError('The RoBo6 score differs from its saved predictions')
        features = notes['features']
        if spec['comparison'].get('source_only'):
            return dict(features_used=features['features'])
        fold = inventory._digest(spec['comparison']['membership'])
        record = self.views['folds'][fold] if 'folds' in self.views else self.views
        order = robo6_inventory.feature_order(record['views'], key, spec, features)
        for view, digest in order.items():
            role = fold, view
            reference, keys = self.identities.setdefault(role, (digest, set()))
            keys.add(key)
            if reference != digest:
                message = f"Different RoBo6 features, order or units for {record['views'][view]['name']}"
                self.identities[role] = (None, keys)
                for affected in keys:
                    self.conflicts[affected] = message
        if key in self.conflicts:
            raise ValueError(self.conflicts[key])
        evidence = dict(features_used=features['features'])
        if spec['split'] != 'validation':
            evidence['selection_hold'] = 'RoBo6 selection requires validation within the released training tracks.'
        return evidence

    def _check_crop(self, result):
        from . import crop_data, crop_evidence

        if self.values is None:
            # A training-only review must also work without the published test file.
            # For a mixed archive the evidence reader restricts each split first.
            splits = {spec['split'] for spec in self.fits.values()}
            self.values = (crop_data.load_training() if splits == {crop_data.TRAIN_SPLIT}
                           else crop_data.load())
            script = sweep.crop_sweep.ADAPTERS[self.task].SCRIPT
            self.crop_script = hashlib.sha256(script.read_bytes()).hexdigest()
            if self.task == 'ucr_crop':
                links = sweep_pairs.pairs(self.fits)
                donors = inventory.crop_donors(self.fits, links)
                for after, before in links.items():
                    group = (before, after, donors.get(after))
                    for unit in group:
                        if unit is not None:
                            self.crop_pairs.setdefault(unit, []).append(group)
        key = result['unit']
        path = sweep.result_file(self.root, self.task, key)
        # This reader checks the ordered samples, feature names, both shapes,
        # saved predictions and accuracy against the original Crop archive.
        spec, meta, score = crop_evidence._read_result(path, self.values)
        if (sweep._json(spec) != sweep._json(self.fits[key]) or score != result['heldout_score']
                or not meta.get('evidence_sha256')):
            raise ValueError('Missing or inconsistent Crop fit evidence')
        script = meta.get('runtime', {}).get('files', {}).get('experiments.papers.crop_fit', {})
        if script.get('sha256') != self.crop_script:
            raise ValueError('Check the Crop fit script against the saved checksum')
        sequence = self.task == 'ucr_crop'
        train, test = meta['train_shape'], meta['test_shape']
        if (spec['comparison']['input'] != ('sequence' if sequence else 'vector')
                or len(train) != (3 if sequence else 2) or train[1:] != test[1:]
                or any(type(n) is not int or n < 1 for n in (*train, *test))):
            raise ValueError('Check the Crop training and held-out feature counts')
        width = train[-1]
        if spec['comparison'].get('source_only'):
            return dict(features_used=width)
        declared = self.views[inventory.view_id(spec)]['width']
        if sequence and 'augmentation' in spec['configuration']:
            declared += meta['view']['augmentation']['width']
        if declared != 'fitted' and width != declared:
            raise ValueError(f"Expected {declared} features for {spec['view']}, found {width}")
        if sequence and spec['split'] in crop_data.VALIDATION_SPLITS:
            self._crop_inputs(key, path, meta)
        return self._feature_count(spec, declared, width, width)

    def _crop_inputs(self, key, path, meta):
        """Compare ordered values and names without retaining the prediction arrays."""
        import numpy as np
        from . import crop_evidence, crop_fit

        view = meta['view']
        parts = ('training', 'heldout')
        digests = [view['input_sha256'][p] for p in parts]
        measured = dict(input_sha256=view['input_sha256'])
        if 'augmentation' in self.fits[key]['configuration']:
            extra = view['augmentation']
            digests.extend(extra[p][role] for p in parts for role in ('starting', 'added'))
            measured['augmentation'] = {p: extra[p] for p in parts}
        if any(not isinstance(d, str) or not re.fullmatch('[0-9a-f]{64}', d) for d in digests):
            raise ValueError('Check the Crop trajectory checksums')
        if key not in self.crop_pairs:
            return
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as saved:
            names = saved['feature_names']
        digest = crop_fit.evidence_digests(dict(feature_names=names))['feature_names']
        if digest != meta['evidence_sha256']['feature_names']:
            raise ValueError('Crop feature names changed during verification')
        self.identities[key] = dict(spec=self.fits[key], preprocessing=meta['preprocessing'],
                                    view=measured, names=names.tolist())
        for before, after, donor in self.crop_pairs[key]:
            if before not in self.identities or after not in self.identities:
                continue
            start, added = self.identities[before], self.identities[after]
            alone = self.identities.get(donor)
            try:
                crop_evidence.verify_pair(start, added, alone)
                names = added['names']
                n = len(start['names'])
                if names[:n] != start['names'] or (alone and names[n:] != alone['names']):
                    raise ValueError('Check the ordered names of the Crop starting and added features')
            except ValueError as exc:
                # Keep the two standalone measurements. The addition cannot
                # support a comparison with those inputs.
                self.conflicts[after] = str(exc)

    @staticmethod
    def _feature_count(spec, declared, width, used):
        evidence = dict(features_used=used)
        if declared == 'fitted' and width in (1, 2):
            # Keep the valid standalone score. An unexpected narrow view still
            # needs its separate addition before the selection is complete.
            evidence['selection_hold'] = (f"{spec['view']} used {width} features. "
                                          'Review the separate whole-view addition before selection.')
        return evidence

    def _check_lsst(self, result):
        from experiments.lsst import read_result as reader

        key = result['unit']
        path = sweep.result_file(self.root, self.task, key)
        evidence = path.parent / 'evidence' / key
        if evidence.is_symlink() or evidence.parent.is_symlink():
            raise ValueError('Expected local LSST evidence for this fit')
        published, _ = reader.published_attempt(path, result)
        if (published.is_symlink() or (published / 'attempt.json').is_symlink()
                or (published / 'details.json').is_symlink()):
            raise ValueError('Expected local LSST inputs and predictions')
        details = reader._read_details(published)
        spec = self.fits[key]
        if self.values is None:
            if not os.environ.get('KIRBY_LSST_DIR'):
                raise ValueError('Set KIRBY_LSST_DIR to verify LSST samples and predictions')
            self.values = reader.data.load(os.environ['KIRBY_LSST_DIR'])
        reader._checked_details(self.values, spec, details, result['heldout_score'])
        if spec['comparison'].get('source_only'):
            return

        start = inventory.view_id(spec)
        inputs = {start: details}
        if 'augmentation' in spec['configuration']:
            from experiments.lsst import augment

            measured = details['augmentation']
            extra = spec['configuration']['augmentation']
            for donor in extra['donors']:
                key_id = inventory.view_id(augment.donor_spec(spec, donor))
                if key_id not in self.views:
                    raise ValueError('Check the standalone LSST input for this addition')
                name = self.views[key_id]['name']
                if self.views[key_id]['narrow'] and measured['whole_sets'] is not True:
                    raise ValueError(f'Expected the whole view for {name}')
                inputs[key_id] = measured['donors'][name]['input']

        pending = {}
        for view, record in inputs.items():
            declared = self.views[view]
            names = record['feature_names']
            factory = record['rep_factories_id']
            if (not isinstance(names, list) or any(type(n) is not int or n < 1
                    for shape in ('train_shape', 'heldout_shape') for n in record[shape])):
                raise ValueError(f"Check the recorded LSST shapes for {declared['name']}")
            if declared['width'] != 'fitted' and len(names) != declared['width']:
                raise ValueError(f"Expected {declared['width']} features for {declared['name']}, "
                                 f"found {len(names)}")
            identity = inventory._digest(names)
            if 'fitted_inputs' in declared:
                expected = declared['fitted_inputs'].get(factory)
                if expected != dict(width=len(names), names_sha256=identity):
                    raise ValueError(f"Check the fitted width and feature order for {declared['name']}")
            # A factory fixes the fold, preprocessing, device and view seed.
            # Different classifiers must see the same fitted input.
            pending[factory, view] = identity
        # A disagreement marks every affected fit. Do not assume that the
        # first file read was correct, or that the standalone fit came first.
        for role, identity in pending.items():
            reference, keys = self.identities.setdefault(role, (identity, set()))
            keys.add(key)
            if reference != identity:
                message = f"Different features or feature order for {self.views[role[1]]['name']}"
                self.identities[role] = (None, keys)
                for affected in keys:
                    self.conflicts[affected] = message
        if key in self.conflicts:
            raise ValueError(self.conflicts[key])
        if 'fitted_inputs' in self.views[start]:
            width = len(details['feature_names'])
            used = len(details.get('augmentation', details)['feature_names'])
            return self._feature_count(spec, self.views[start]['width'], width, used)
