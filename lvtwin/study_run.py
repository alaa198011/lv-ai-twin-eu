"""Frozen run identity and completeness checks for the three study stages."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import platform

from .runner import LEVEL_CASES, P1_LEVELS, P2_LEVELS, seed_for

AI_LEVELS = ("L2", "L2U", "L2C")
STAT_LIMITS = ("service_noninferiority_margin_kWh", "central_equivalence_margin_vuf_pp",
               "unsafe_episode_rate_upper_limit")


def digest_json(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def lock_directory(out):
    """Serialize writes to one experiment directory, including resumed runs."""
    @contextmanager
    def locked():
        lock = out / ".study-active"
        try:
            lock.mkdir()
        except FileExistsError as error:
            raise RuntimeError(f"{out} is locked by another invocation. Use a separate --out directory.") from error
        try:
            yield
        finally:
            lock.rmdir()
    return locked()


def resolved_engine(requested):
    if requested != "numpy":
        try:
            import opendssdirect  # noqa: F401
        except (ImportError, OSError) as error:
            if requested == "opendss":
                raise RuntimeError("OpenDSS could not be loaded. Install requirements-opendss.txt.") from error
        else:
            return "opendss"
    return "numpy"


def package_versions():
    versions = {}
    for dist in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "PyYAML",
                 "opendssdirect.py", "dss-python", "dss-python-backend"):
        try:
            versions[dist] = version(dist)
        except PackageNotFoundError:
            versions[dist] = None
    return versions


def settings_for(study, mode):
    settings = dict(study["profiles"][mode])
    if mode == "full":
        settings.update(cases=list(range(1, 16)), n_test=study["final_seeds_per_case"],
                        train_per_case=study["split"]["train_per_case"], val_per_case=study["split"]["val_per_case"],
                        training_dt_s=study["training_dt_s"], n_case15=study["final_case15_seeds"])
    settings.setdefault("n_case15", settings["n_test"])
    for key in ("n_test", "n_case15", "train_per_case", "val_per_case", "training_dt_s"):
        if not isinstance(settings[key], int) or settings[key] <= 0:
            raise ValueError(f"{mode}.{key} must be a positive integer")
    if max(settings["n_test"], settings["n_case15"], settings["train_per_case"],
           settings["val_per_case"], study["pilot"]["seeds_per_case"]) > 1000:
        raise ValueError("Seed counts cannot exceed 1000 with the case seed stride.")
    if study["multiplicity"] != {"method": "holm", "alpha": 0.05}:
        raise ValueError("The release implements the predeclared Holm rule at alpha 0.05.")
    floor = study["estimator_current_margin_floor_pu"]
    if not isinstance(floor, (int, float)) or not math.isfinite(floor) or floor < 0:
        raise ValueError("Estimator current-margin floor must be nonnegative and finite.")
    if 60 % settings["training_dt_s"]:
        raise ValueError("training_dt_s must divide one minute")
    if float(settings["duration_h"]) * 3600 < 60:
        raise ValueError("Episodes must be at least one minute long")
    for name in STAT_LIMITS:
        value = study["decision_limits"][name]
        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be null or a nonnegative finite value")
        if value is not None and name != STAT_LIMITS[0] and value <= 0:
            raise ValueError(f"{name} must be positive when configured")
    rate = study["decision_limits"][STAT_LIMITS[-1]]
    if rate is not None and rate >= 1:
        raise ValueError(f"{STAT_LIMITS[-1]} must be less than one")
    if mode == "full" and rate is not None and 1 - 0.05 ** (1 / settings["n_case15"]) > rate:
        raise ValueError("The configured case-15 sample cannot meet its risk limit even with zero events.")
    return settings


def planned_manifest(study, settings):
    """The frozen test seed list for a mode (case 15 has its own, larger seed count)."""
    return {"cases": {str(c): [seed_for(study, "test", c, i)
                               for i in range(settings["n_case15"] if c == 15 else settings["n_test"])]
                      for c in settings["cases"]}}


def study_identity(out, root, requested_engine, mode, stage, study, settings):
    path = out / "study_manifest.json"
    existing = json.loads(path.read_text()) if path.exists() else None
    if not existing and stage not in ("1", "pilot", "all"):
        raise RuntimeError("Start this output directory with stage 1 or the pilot stage.")
    helper_files = {".study-active", ".runner.pid", "run_log.txt"}   # lock and the run_study.py log/pid
    if not existing and any(entry.name not in helper_files for entry in out.iterdir()):
        raise RuntimeError(f"{out} contains outputs without a study manifest. Choose a new --out directory.")
    engine = existing["engine"] if existing and requested_engine is None else resolved_engine(requested_engine or "auto")
    if stage != "3":
        resolved_engine(engine)
    inputs = sorted([root / "run_all.py", *root.glob("requirements*.txt"),
                     *root.glob("config/*.yaml"), *root.glob("lvtwin/*.py")])
    versions = package_versions()
    platform_id = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()}
    if existing and stage == "3":
        # Reporting uses completed CSVs and requires neither the original solver nor the training runtime.
        versions = existing["packages"]
        platform_id = existing["runtime"]
    identity = {"schema": 1, "mode": mode, "engine": engine, "settings": settings, "packages": versions,
                "runtime": platform_id,
                "inputs": {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in inputs}}
    if existing and identity != existing:
        changed = [key for key, value in identity.items() if existing.get(key) != value]
        raise RuntimeError(f"Study inputs changed ({', '.join(changed)}). Choose a new --out directory.")
    if not existing:
        write_json(path, identity)

    manifest = planned_manifest(study, settings)
    manifest_path = out / "test_manifest.json"
    checksum = digest_json(manifest["cases"])
    hash_path = out / "test_manifest.sha256"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("Frozen test seed list differs from the study configuration.")
    else:
        write_json(manifest_path, manifest)
    if hash_path.exists() and hash_path.read_text().strip() != checksum:
        raise RuntimeError("Frozen test manifest checksum mismatch.")
    hash_path.write_text(checksum + "\n")
    return identity, manifest, checksum


def test_jobs(manifest, part):
    levels = P1_LEVELS if part == 1 else P2_LEVELS if part == 2 else P1_LEVELS + P2_LEVELS
    return [(level, int(case), seed, index == 0)
            for case, seeds in manifest["cases"].items()
            for level in levels if int(case) in LEVEL_CASES[level]
            for index, seed in enumerate(seeds)]


def validate_rows(df, jobs, identity, *, split="test", allow_incomplete=False):
    keys = list(df[["level", "case", "seed"]].itertuples(index=False, name=None))
    expected = {(level, case, seed) for level, case, seed, _ in jobs}
    missing, extra = expected - set(keys), set(keys) - expected
    if (missing and not allow_incomplete) or extra or len(keys) != len(set(keys)):
        raise RuntimeError(f"Run matrix incomplete or inconsistent: {len(missing)} missing, {len(extra)} unexpected, "
                           f"{len(keys) - len(set(keys))} duplicate")
    expected_duration = identity["settings"]["duration_h"] if split == "test" else 24
    if not (df.engine.eq(identity["engine"]) & df.split.eq(split)
            & df.dt_s.eq(1) & df.duration_h.eq(expected_duration)).all():
        raise RuntimeError("Run rows do not match the frozen solver, split, time step, or episode duration")
    ai = df[df.level.isin(AI_LEVELS)]
    if len(ai) and ("ai_available" not in ai or not ai.ai_available.eq(1).all()):
        raise RuntimeError("An AI-labelled run has no trained AI model")
    for metric in ("service_cost", "I_N_mean_A", "violations_s", "VUF_mean_pct", "overload_s"):
        if not df[metric].map(math.isfinite).all():
            raise RuntimeError(f"Nonfinite result in {metric}")
    return df
