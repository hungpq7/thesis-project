"""Persistence for tuned ranker parameters."""
import csv
import json
from tempfile import NamedTemporaryFile


FIELDS = ("product", "algorithm", "label", "objective", "param_name", "param_value", "seconds")


def _read_params(path):
    params = {}
    seconds = {}
    if not path.exists():
        return params, seconds
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["product"]), row["label"], row["objective"], row["algorithm"])
            params.setdefault(key, {})[row["param_name"]] = json.loads(row["param_value"])
            if row.get("seconds"):
                seconds[key] = float(row["seconds"])
    return params, seconds


def load_params(path):
    params, _ = _read_params(path)
    return params


def save_params(path, updates, durations=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    params, seconds = _read_params(path)
    params.update(updates)
    for key in updates:
        seconds.pop(key, None)
    seconds.update(durations or {})
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary_path = path.parent / stream.name
        try:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for key, values in sorted(params.items(), key=lambda item: (item[0][3], item[0][1], item[0][2], item[0][0])):
                product, label, objective, algorithm = key
                for param_name, param_value in sorted(values.items()):
                    writer.writerow((product, algorithm, label, objective, param_name,
                                     json.dumps(param_value), seconds.get(key, "")))
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
