"""Minimal compatibility shim for TensorBoard on setuptools>=82."""

from importlib import metadata

from packaging.version import parse as parse_version


class _EntryPointCompat:
    def __init__(self, entry_point):
        self._entry_point = entry_point
        self.name = entry_point.name
        self.group = entry_point.group
        self.value = entry_point.value

    def load(self):
        return self._entry_point.load()

    def resolve(self):
        return self._entry_point.load()


def iter_entry_points(group, name=None):
    entry_points = metadata.entry_points()
    if hasattr(entry_points, "select"):
        matches = entry_points.select(group=group)
    else:
        matches = entry_points.get(group, [])
    if name is not None:
        matches = [entry_point for entry_point in matches if entry_point.name == name]
    return [_EntryPointCompat(entry_point) for entry_point in matches]
