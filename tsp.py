"""Построение открытого маршрута методом ближайшего соседа."""

import argparse
import csv
import math
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import TypeVar

T = TypeVar("T", bound=Hashable)
Points = dict[int, tuple[int, int]]
FIELDS = {"id", "region", "municipality", "settlement", "type", "latitude_dd", "longitude_dd"}


def nearest_neighbor(
    items: Sequence[T], start: T, cost: Callable[[T, T], float]
) -> list[T]:
    """Обойти элементы за O(N²) времени и O(N) памяти, сохраняя порядок при равной стоимости."""
    remaining = list(items)
    if not remaining:
        raise ValueError("Набор элементов пуст")
    if len(set(remaining)) != len(remaining):
        raise ValueError("Элементы должны быть уникальными")
    if start not in remaining:
        raise ValueError(f"Начальный элемент {start!r} отсутствует")

    remaining.remove(start)
    route = [start]
    while remaining:
        neighbor = min(remaining, key=lambda item: cost(route[-1], item))
        route.append(neighbor)
        remaining.remove(neighbor)
    return route


def read_points(source: Path) -> Points:
    """Прочитать координаты населённых пунктов из CSV."""
    points = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
        if not header:
            raise ValueError("Входной файл пуст")
        delimiter = ";" if ";" in header else ","
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=delimiter, strict=True)
        try:
            fields = reader.fieldnames or []
            if set(fields) != FIELDS or len(fields) != len(FIELDS):
                raise ValueError("Неверный состав полей заголовка")

            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Ожидалось {len(FIELDS)} полей")
                point_id = int(row["id"])
                if point_id in points:
                    raise ValueError(f"повторный id {point_id}")
                points[point_id] = (int(row["latitude_dd"]), int(row["longitude_dd"]))
        except (csv.Error, ValueError) as error:
            raise ValueError(f"Строка {reader.reader.line_num}: {error}") from error

    if not points:
        raise ValueError("В файле нет населённых пунктов")
    return points


def _distance(first: tuple[int, int], second: tuple[int, int]) -> float:
    """Вернуть расстояние между двумя точками."""
    x1, y1 = first
    x2, y2 = second
    return math.hypot(x1 - x2, y1 - y2)


def two_opt(route: list[int], points: Points) -> None:
    """Сократить маршрут на месте, сохранив старт."""
    n = len(route)
    changed = True
    while changed:
        changed = False
        for i in range(1, n - 1):
            a, b = points[route[i - 1]], points[route[i]]
            old = _distance(a, b)
            best_j = i
            best_gain = 1e-10

            for j in range(i + 1, n):
                c = points[route[j]]
                gain = old - _distance(a, c)
                if j + 1 < n:
                    d = points[route[j + 1]]
                    gain += _distance(c, d) - _distance(b, d)
                if gain > best_gain:
                    best_gain = gain
                    best_j = j

            if best_j > i:
                route[i:best_j + 1] = reversed(route[i:best_j + 1])
                changed = True


def build_route(points: Points, start: int = 3753) -> list[int]:
    """Построить маршрут ближайшего соседа и улучшить его методом 2-opt."""
    route = nearest_neighbor(sorted(points), start, lambda a, b: _distance(points[a], points[b]))
    two_opt(route, points)
    return route


def distances(route: Sequence[int], points: Points) -> list[float]:
    """Вычислить длины переходов без возврата к старту."""
    try:
        coordinates = [points[item] for item in route]
    except KeyError as error:
        raise ValueError(f"Неизвестный id {error.args[0]}") from error
    return [_distance(first, second) for first, second in zip(coordinates, coordinates[1:])]


def write_solution(output: Path, lengths: Sequence[float]) -> None:
    """Проверить все длины до открытия файла и записать пронумерованные переходы."""
    for index, length in enumerate(lengths):
        if not math.isfinite(length) or length < 0:
            raise ValueError(f"Недопустимая длина перехода {index}")
    with output.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, delimiter=";", lineterminator="\n").writerows(enumerate(lengths))


def main() -> None:
    """Прочитать параметры командной строки и сохранить результат."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV с населёнными пунктами")
    parser.add_argument("--output", type=Path, required=True, help="CSV с длинами переходов")
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Входной и выходной файлы совпадают")
        points = read_points(args.input)
        route = build_route(points)
        write_solution(args.output, distances(route, points))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
