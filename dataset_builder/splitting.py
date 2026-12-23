from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random


SPLITS = ("train", "val", "test")


def apportion(total, weights):
    weight_sum = sum(weights)
    if weight_sum <= 0 or any(weight < 0 for weight in weights):
        raise ValueError(f"Invalid allocation weights: {weights}")
    base, remainders = zip(*(divmod(total * weight, weight_sum) for weight in weights))
    result = list(base)
    order = sorted(range(len(weights)), key=lambda index: -remainders[index])
    for index in order[:total - sum(result)]:
        result[index] += 1
    return result


def group_key(candidate):
    return f"{candidate.source}/{candidate.group}"


@dataclass
class Group:
    key: str
    indexes: list[int]
    sources: Counter
    fixed_split: str | None


def make_groups(items, similar_groups, fixed_splits):
    parents = {group_key(item.candidate): group_key(item.candidate) for item in items}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for first, second in similar_groups:
        root_a, root_b = sorted((find(first), find(second)))
        parents[root_b] = root_a
    members = defaultdict(list)
    for index, item in enumerate(items):
        members[find(group_key(item.candidate))].append(index)
    groups = []
    for key, indexes in members.items():
        sources = Counter(items[index].candidate.source for index in indexes)
        pinned = {fixed_splits[source] for source in sources if source in fixed_splits}
        if len(pinned) > 1:
            raise ValueError(f"Similar images tie {key} to multiple fixed splits")
        groups.append(Group(key, indexes, sources, next(iter(pinned), None)))
    return groups


def exact_assignment(groups, limits, preferred):
    """Track reachable (validation, test) counts as rows of integer bitsets."""
    _, val_limit, test_limit = (limits[split] for split in SPLITS)
    mask = (1 << (test_limit + 1)) - 1
    history = [[1] + [0] * val_limit]
    for group in groups:
        size = len(group.indexes)
        previous = history[-1]
        next_rows = previous.copy()
        for val, test_bits in enumerate(previous):
            next_rows[val] |= (test_bits << size) & mask
            if val + size <= val_limit:
                next_rows[val + size] |= test_bits
        history.append(next_rows)
    if not (history[-1][val_limit] >> test_limit) & 1:
        raise ValueError(f"Cannot achieve {limits} with whole capture groups")

    result = {}
    val, test = val_limit, test_limit
    for group, previous in zip(reversed(groups), reversed(history[:-1])):
        size = len(group.indexes)
        order = sorted(SPLITS, key=lambda split: split != preferred.get(group.key))
        for split in order:
            old_val = val - (size if split == "val" else 0)
            old_test = test - (size if split == "test" else 0)
            if old_val >= 0 and old_test >= 0 and (previous[old_val] >> old_test) & 1:
                result[group.key] = split
                val, test = old_val, old_test
                break
    return result


def split_groups(items, similar_groups, fixed_splits, weights, seed):
    groups = make_groups(items, similar_groups, fixed_splits)
    proportions = [weights[split] for split in SPLITS]
    targets = dict(zip(SPLITS, apportion(len(items), proportions)))
    remaining = targets.copy()
    totals = Counter(item.candidate.source for item in items)
    by_source = {split: Counter() for split in SPLITS}
    assigned = {}
    free = []
    for group in groups:
        if group.fixed_split is None:
            free.append(group)
            continue
        split = group.fixed_split
        assigned[group.key] = split
        remaining[split] -= len(group.indexes)
        by_source[split].update(group.sources)
    if min(remaining.values()) < 0:
        raise ValueError(f"Fixed groups exceed the available split sizes {targets}")

    for_free = remaining.copy()
    rng = Random(seed)
    rng.shuffle(free)
    free.sort(key=lambda group: -len(group.indexes))
    preferred = {}
    for group in free:
        size = len(group.indexes)
        possible = [split for split in SPLITS if remaining[split] >= size]
        if not possible:
            break

        def cost(split):
            fraction = weights[split] / sum(proportions)
            balance = 0.0
            for source, count in group.sources.items():
                desired = totals[source] * fraction
                before = by_source[split][source] - desired
                balance += ((before + count) ** 2 - before ** 2) / max(1.0, desired)
            fill = (targets[split] - remaining[split] + size) / targets[split]
            return balance + fill, fill

        split = min(possible, key=cost)
        preferred[group.key] = split
        remaining[split] -= size
        by_source[split].update(group.sources)
    if len(preferred) != len(free):
        preferred = exact_assignment(free, for_free, preferred)
    assigned.update(preferred)
    mapping = {}
    for group in groups:
        for index in group.indexes:
            mapping[index] = (assigned[group.key], group.key)
    return mapping, targets
