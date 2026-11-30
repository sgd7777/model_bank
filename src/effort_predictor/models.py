"""Two separately fitted requirement-level classifiers, not task-level heads."""
from __future__ import annotations

from collections import Counter
from importlib import metadata
from pathlib import Path
import copy

from .common import read_json, write_json, digest
from .dataset import ROLES, validate_training_rows, parse_time
from .features import FEATURE_NAMES, NUMERIC, learner_row, schema_dict
from .grading import band_for_hours, band_range
from .metrics import classification_metrics


class DualEffortClassifier:
    def __init__(self, backend: str = "catboost"):
        if backend not in ("catboost", "logistic"):
            raise ValueError("backend必须是catboost或logistic。")
        self.backend = backend
        self.heads = {}
        self.metadata = {}
        self.artifact_dir = None
        self.system_catalog_snapshot = None

    def _inputs(self, rows):
        values = [learner_row(row["features"]) for row in rows]
        return [[v[k] for k in FEATURE_NAMES] for v in values] if self.backend == "catboost" else values

    def fit(self, train: list[dict], validation: list[dict], config: dict) -> dict:
        fingerprint = validate_training_rows(train, validation, config)
        if self.backend == "catboost":
            try:
                from catboost import CatBoostClassifier
            except ImportError as e:
                raise ValueError("尚未安装CatBoost，按 requirements-training.txt 准备依赖；或者使用 --backend logistic 跑基线。") from e
        else:
            from sklearn.pipeline import make_pipeline
            from sklearn.feature_extraction import DictVectorizer
            from sklearn.linear_model import LogisticRegression
        reports = {}
        names = [b["name"] for b in config["bands"]]
        role_meta = {}
        for role in ROLES:
            # Missing testing labels never remove an otherwise valid development example.
            tr = [r for r in train if r[role + "_hours"] is not None]
            va = [r for r in validation if r[role + "_hours"] is not None]
            y = [band_for_hours(r[role + "_hours"], config) for r in tr]
            yv = [band_for_hours(r[role + "_hours"], config) for r in va]
            if self.backend == "catboost":
                head = CatBoostClassifier(**config["training"]["catboost"], loss_function="MultiClass",
                                          random_seed=config["training"]["random_seed"], allow_writing_files=False)
                known = [r for r,label in zip(va,yv) if label in set(y)]
                kwargs = {}
                if known:
                    kwargs = {"eval_set": (self._inputs(known), [band_for_hours(r[role + "_hours"],config) for r in known]),
                              "early_stopping_rounds": 30, "use_best_model": True}
                head.fit(self._inputs(tr), y, cat_features=list(range(len(NUMERIC),len(FEATURE_NAMES))), verbose=False, **kwargs)
            else:
                head = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=config["training"]["random_seed"]))
                head.fit(self._inputs(tr), y)
            self.heads[role] = head
            role_meta[role] = {"training_samples": len(tr), "validation_samples": len(va),
                               "training_distribution": dict(Counter(y)), "trained_classes": [str(x) for x in head.classes_],
                               "unseen_training_classes": [n for n in names if n not in set(y)]}
            prob = self._probabilities(role, va, names)
            predicted = [max(p, key=p.get) for p in prob]
            reports[role] = {"candidate": classification_metrics(yv, predicted, prob, names),
                             "baselines": self._baseline_report(tr, va, y, yv, names),
                             "class_coverage": role_meta[role]}
        packages = {}
        for name in ("scikit-learn", "catboost", "joblib"):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                packages[name] = None
        self.metadata = {"artifact_version": "dual-effort-v1", "backend": self.backend, "status": "trained_requires_validation",
                         "pipeline_fingerprint": fingerprint, "feature_schema": schema_dict(),
                         "bands": config["bands"], "hours_per_person_day": config["hours_per_person_day"],
                         "label_kind": config["training"]["label_kind"], "scope_version": config["training"]["scope_version"],
                         "config": copy.deepcopy(config), "config_sha256": digest(config), "roles": role_meta,
                         "seen_system_ids": sorted({r["features"]["primary_system_id"] for r in train}),
                         "training_ids": [r["requirement_id"] for r in train],
                         "validation_ids": [r["requirement_id"] for r in validation],
                         "training_family_ids": sorted({r["family_id"] for r in train}),
                         "validation_family_ids": sorted({r["family_id"] for r in validation}),
                         "training_content_fingerprints": sorted({r["content_fingerprint"] for r in train}),
                         "validation_content_fingerprints": sorted({r["content_fingerprint"] for r in validation}),
                         "latest_development_time": max((r[k] for r in train + validation for k in ('estimation_as_of','label_confirmed_at')), key=parse_time),
                         "probability_calibration": "not_calibrated", "package_versions": packages}
        from .common import ROOT
        catalog = Path(config.get('system_profiles',{}).get('path','data/system_profiles/profiles.json'))
        if not catalog.is_absolute():catalog = ROOT / catalog
        self.system_catalog_snapshot = read_json(catalog) if catalog.is_file() else None
        self.metadata['system_catalog_sha256'] = digest(self.system_catalog_snapshot) if self.system_catalog_snapshot is not None else 'none'
        if any(row.get('system_context',{}).get('catalog_sha256',self.metadata['system_catalog_sha256']) != self.metadata['system_catalog_sha256'] for row in train + validation):
            raise ValueError('系统档案已在特征生成后变更；请统一重新生成特征再训练。')
        return reports

    @staticmethod
    def _baseline_report(tr, va, y, yv, names):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        majority = Counter(y).most_common(1)[0][0]
        p0 = [{n:float(n == majority) for n in names} for _ in va]
        report = {"global_mode": classification_metrics(yv,[majority] * len(va),p0,names)}
        if not all(r.get("summary", "").strip() for r in tr + va):
            report["text_tfidf_logistic"] = {"status": "empty_canonical_summary"}
            return report
        baseline = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2,4), max_features=5000),
                                 LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
        baseline.fit([r["summary"] for r in tr],y)
        raw = baseline.predict_proba([r["summary"] for r in va])
        probs = [{n:0.0 for n in names} for _ in va]
        for p, values in zip(probs,raw):
            p.update({str(c):float(v) for c,v in zip(baseline.classes_,values)})
        report["text_tfidf_logistic"] = classification_metrics(yv,[max(p,key=p.get) for p in probs],probs,names)
        return report

    def _probabilities(self, role, rows, names):
        head = self.heads[role]
        raw = head.predict_proba(self._inputs(rows))
        result = []
        for values in raw:
            item = {n:0.0 for n in names}
            item.update({str(c):float(v) for c,v in zip(head.classes_,values)})
            result.append(item)
        return result

    def predict(self, features: dict, fingerprint: str) -> dict:
        if fingerprint != self.metadata["pipeline_fingerprint"]:
            raise ValueError("当前提取流水线与模型包版本不符；禁止混用规则/LLM或不同版本特征。")
        cfg = self.metadata["config"]
        names = [b["name"] for b in cfg["bands"]]
        unseen = features["primary_system_id"] not in self.metadata["seen_system_ids"]
        result = {"status": "trained_requires_review", "probability_calibration": "not_calibrated",
                  "needs_human_review": True, "unseen_system": unseen,
                  "label_kind": self.metadata["label_kind"], "scope_version": self.metadata["scope_version"]}
        for role in ROLES:
            p = self._probabilities(role,[{"features": features}],names)[0]
            band = max(p,key=p.get)
            result[role] = {"band": band, "range": band_range(band,cfg), "probabilities": p,
                            "unseen_training_classes": self.metadata["roles"][role]["unseen_training_classes"]}
        return result

    def save(self, folder: Path, report: dict) -> None:
        if folder.exists() and any(folder.iterdir()):
            raise ValueError("模型输出目录非空，请用新的版本目录，避免覆盖旧模型。")
        folder.mkdir(parents=True,exist_ok=True)
        for role, head in self.heads.items():
            if self.backend == "catboost":
                head.save_model(str(folder / f"{role}.cbm"))
            else:
                import joblib
                joblib.dump(head,folder / f"{role}.joblib")
        write_json(folder / "model_manifest.json",self.metadata)
        write_json(folder / "validation_metrics.json",report)
        if self.system_catalog_snapshot is not None:
            write_json(folder / 'system_profiles_snapshot.json',self.system_catalog_snapshot)
        self.artifact_dir = folder.resolve()

    def inference_config(self):
        config = copy.deepcopy(self.metadata['config'])
        if self.artifact_dir is not None:
            # Even a missing original catalog must remain missing after migration.
            config['system_profiles'] = {'path':str(self.artifact_dir / 'system_profiles_snapshot.json')}
        return config

    @classmethod
    def load(cls, folder: Path):
        meta = read_json(folder / "model_manifest.json")
        if meta["artifact_version"] != "dual-effort-v1" or meta["feature_schema"] != schema_dict():
            raise ValueError("模型包契约不兼容。")
        model = cls(meta["backend"])
        model.metadata = meta
        model.artifact_dir = folder.resolve()
        snapshot = folder / 'system_profiles_snapshot.json'
        model.system_catalog_snapshot = read_json(snapshot) if snapshot.is_file() else None
        if (digest(model.system_catalog_snapshot) if model.system_catalog_snapshot is not None else 'none') != meta.get('system_catalog_sha256','none'):
            raise ValueError('模型包系统档案快照缺失或被修改。')
        for role in ROLES:
            if model.backend == "catboost":
                from catboost import CatBoostClassifier
                head = CatBoostClassifier()
                head.load_model(str(folder / f"{role}.cbm"))
            else:
                import joblib
                head = joblib.load(folder / f"{role}.joblib")
            model.heads[role] = head
        return model

    def evaluate(self, rows: list[dict], partition: str) -> dict:
        cfg = self.metadata["config"]
        names = [b["name"] for b in cfg["bands"]]
        if not rows:
            raise ValueError("评价集为空。")
        for row in rows:
            if row.get("split") != partition or row["pipeline_fingerprint"] != self.metadata["pipeline_fingerprint"]:
                raise ValueError("评价数据分区或特征流水线不匹配。")
            if row.get("label_kind") != self.metadata["label_kind"] or row.get("scope_version") != self.metadata["scope_version"] or row.get("label_quality") != "verified":
                raise ValueError("评价标签口径未核验或不匹配。")
        if partition == "test":
            for key, modelkeys in (("requirement_id",("training_ids","validation_ids")),
                                   ("family_id",("training_family_ids","validation_family_ids")),
                                   ("content_fingerprint",("training_content_fingerprints","validation_content_fingerprints"))):
                used = set().union(*(set(self.metadata[k]) for k in modelkeys))
                if used & {r[key] for r in rows}:
                    raise ValueError("测试集与训练/验证集存在重叠：" + key)
            if min(parse_time(r["estimation_as_of"]) for r in rows) <= parse_time(self.metadata["latest_development_time"]):
                raise ValueError("测试集估算时点必须晚于训练和验证。")
        result = {"partition": partition, "roles": {}}
        for role in ROLES:
            valid = [r for r in rows if r[role + "_hours"] is not None]
            if not valid:
                result["roles"][role] = {"sample_count": 0}
                continue
            truth = [band_for_hours(r[role + "_hours"],cfg) for r in valid]
            prob = self._probabilities(role,valid,names)
            result["roles"][role] = classification_metrics(truth,[max(p,key=p.get) for p in prob],prob,names)
        # Per-system reports expose cold-start limitations, not a claim of a dedicated system-holdout experiment.
        result["per_system"] = {}
        for system in sorted({r["features"]["primary_system_id"] for r in rows}):
            result["per_system"][system] = {}
            for role in ROLES:
                valid = [r for r in rows if r["features"]["primary_system_id"] == system and r[role + "_hours"] is not None]
                if valid:
                    prob = self._probabilities(role,valid,names)
                    truth = [band_for_hours(r[role + "_hours"],cfg) for r in valid]
                    result["per_system"][system][role] = classification_metrics(truth,[max(p,key=p.get) for p in prob],prob,names)
        return result
