# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import os
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import exifread

try:  # Installed package
    from .utils import ensure_dir, list_images
except ImportError:  # Legacy direct import after adding orthoGEN/ to sys.path
    from utils import ensure_dir, list_images


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def read_exif_gps(path: str) -> Optional[Tuple[float, float]]:
    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False, strict=False)
        lat_ref = tags.get("GPS GPSLatitudeRef")
        lon_ref = tags.get("GPS GPSLongitudeRef")
        lat = tags.get("GPS GPSLatitude")
        lon = tags.get("GPS GPSLongitude")
        if not (lat and lon and lat_ref and lon_ref):
            return None

        def _to_deg(values):
            d, m, s = [float(x.num) / float(x.den) for x in values.values]
            return d + m / 60.0 + s / 3600.0

        lat_deg = _to_deg(lat)
        lon_deg = _to_deg(lon)
        if str(lat_ref.values[0]) in ("S", "s"):
            lat_deg *= -1
        if str(lon_ref.values[0]) in ("W", "w"):
            lon_deg *= -1
        return lat_deg, lon_deg
    except Exception:
        return None


def read_exif_time(path: str) -> Optional[float]:
    """Return EXIF DateTimeOriginal as unix timestamp (seconds)."""
    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False, strict=False)
        dt = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        if not dt:
            return None
        txt = str(dt)
        # Expect format "YYYY:MM:DD HH:MM:SS"
        from datetime import datetime

        return datetime.strptime(txt, "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        return None


def chunk_images(images: Sequence[str], chunk_size: int, overlap: int) -> List[List[str]]:
    if chunk_size <= 0:
        return [list(images)]
    chunks: List[List[str]] = []
    start = 0
    n = len(images)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(list(images[start:end]))
        if end == n:
            break
        start = end - overlap
    return chunks


def _ensure_connectivity(images: Sequence[str], neighbors: Dict[str, Set[str]], min_chain: bool = True) -> None:
    if min_chain:
        for i in range(len(images) - 1):
            a, b = images[i], images[i + 1]
            neighbors[a].add(b)
            neighbors[b].add(a)

    seen: Set[str] = set()
    def bfs(seed: str) -> Set[str]:
        comp = set()
        queue = deque([seed])
        while queue:
            node = queue.popleft()
            if node in comp:
                continue
            comp.add(node)
            queue.extend(neighbors[node])
        return comp

    if not images:
        return

    comp = bfs(images[0])
    if len(comp) == len(images):
        return
    remaining = [im for im in images if im not in comp]
    last = images[0]
    for img in remaining:
        neighbors[last].add(img)
        neighbors[img].add(last)
        comp.update(bfs(img))
        last = img


def _bridge_chunk_boundaries(images: Sequence[str], chunk_size: int, overlap: int, neighbors: Dict[str, Set[str]]) -> None:
    if chunk_size <= 0 or overlap <= 0:
        return
    n = len(images)
    start = 0
    while True:
        end = min(start + chunk_size, n)
        next_start = end - overlap
        if end >= n or next_start >= n:
            break
        left = images[end - overlap : end]
        right = images[end : min(end + overlap, n)]
        for a in left:
            for b in right:
                neighbors[a].add(b)
                neighbors[b].add(a)
        start = next_start
        if start >= n:
            break


def build_sequential_neighbors(
    images: Sequence[str], m: int, chunk_size: int, overlap: int
) -> Dict[str, Set[str]]:
    neighbors: Dict[str, Set[str]] = defaultdict(set)
    for idx, img in enumerate(images):
        low = max(0, idx - m)
        high = min(len(images), idx + m + 1)
        for j in range(low, high):
            if j == idx:
                continue
            neighbor = images[j]
            neighbors[img].add(neighbor)
            neighbors[neighbor].add(img)
    _bridge_chunk_boundaries(images, chunk_size, overlap, neighbors)
    _ensure_connectivity(images, neighbors)
    return neighbors


def build_gps_neighbors(
    images: Sequence[str],
    gps: Dict[str, Tuple[float, float]],
    radius_m: float,
    max_degree: int,
    fallback_m: int,
    chunk_size: int,
    overlap: int,
) -> Dict[str, Set[str]]:
    neighbors: Dict[str, Set[str]] = defaultdict(set)
    for i, img in enumerate(images):
        if img not in gps:
            continue
        lat1, lon1 = gps[img]
        candidates: List[Tuple[float, str]] = []
        for j, other in enumerate(images):
            if i == j or other not in gps:
                continue
            lat2, lon2 = gps[other]
            dist = haversine_m(lat1, lon1, lat2, lon2)
            if dist <= radius_m:
                candidates.append((dist, other))
        candidates.sort(key=lambda x: x[0])
        for _, other in candidates[:max_degree]:
            neighbors[img].add(other)
            neighbors[other].add(img)

    # GPS can be sparse; inject sequential backup edges.
    seq_neighbors = build_sequential_neighbors(images, max(2, fallback_m), chunk_size, overlap)
    for img, nbs in seq_neighbors.items():
        neighbors[img].update(nbs)
    _ensure_connectivity(images, neighbors)
    return neighbors


def parse_neighbor_file(path: str) -> Dict[str, Set[str]]:
    neighbors: Dict[str, Set[str]] = defaultdict(set)
    tree = ET.parse(path)
    root = tree.getroot()
    for img_el in root.findall("Image"):
        name = img_el.attrib.get("Name")
        if not name:
            continue
        for cple in img_el.findall("Cple"):
            other = cple.attrib.get("Name")
            if other:
                neighbors[name].add(other)
                neighbors[other].add(name)
    return neighbors


def write_neighbor_xml(neighbors: Dict[str, Iterable[str]], path: str) -> None:
    ensure_dir(Path(path).parent.as_posix())
    root = ET.Element("Images")
    for img in sorted(neighbors.keys()):
        img_el = ET.SubElement(root, "Image", {"Name": img})
        for nb in sorted(set(neighbors[img])):
            ET.SubElement(img_el, "Cple", {"Name": nb})
    tree = ET.ElementTree(root)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def write_mm3d_rel(neighbors: Dict[str, Iterable[str]], path: str) -> None:
    """Write neighbor graph in MicMac SauvegardeNamedRel format."""
    ensure_dir(Path(path).parent.as_posix())
    seen = set()
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" ?>\n')
        f.write("<SauvegardeNamedRel>\n")
        for img in sorted(neighbors.keys()):
            for nb in sorted(set(neighbors[img])):
                if img == nb:
                    continue
                a, b = sorted((img, nb))
                key = (a, b)
                if key in seen:
                    continue
                seen.add(key)
                f.write(f"  <Cple>{a} {b}</Cple>\n")
        f.write("</SauvegardeNamedRel>\n")


def _time_order_with_fallback(images: Sequence[str], times: Dict[str, float]) -> List[str]:
    """Sort by capture time without dropping files whose EXIF time is absent.

    Missing timestamps are interpolated from their neighbours in the stable
    filename order.  This keeps every source image in the graph and gives the
    ordinary sequential edges a useful fallback for partially tagged flights.
    """
    if not times:
        return list(images)
    known = [(idx, float(times[name])) for idx, name in enumerate(images) if name in times]
    estimates: Dict[str, float] = dict(times)
    for idx, name in enumerate(images):
        if name in estimates:
            continue
        before = next(((pos, ts) for pos, ts in reversed(known) if pos < idx), None)
        after = next(((pos, ts) for pos, ts in known if pos > idx), None)
        if before and after and after[0] != before[0]:
            ratio = (idx - before[0]) / (after[0] - before[0])
            estimates[name] = before[1] + ratio * (after[1] - before[1])
        elif before:
            estimates[name] = before[1] + (idx - before[0]) * 1e-3
        elif after:
            estimates[name] = after[1] - (after[0] - idx) * 1e-3
        else:  # Defensive; ``known`` is non-empty here.
            estimates[name] = float(idx)
    original_rank = {name: idx for idx, name in enumerate(images)}
    return sorted(images, key=lambda name: (estimates[name], original_rank[name]))


def build_neighbor_graph(
    images_dir: str,
    strategy: str,
    params: Dict,
    chunk_size: int,
    overlap: int,
    user_neighbor_file: Optional[str] = None,
) -> Tuple[List[str], Dict[str, Set[str]]]:
    images = list_images(images_dir)
    max_workers = max(2, min(8, os.cpu_count() or 4))
    if strategy == "sequential":
        m = int(params.get("m", 8))
        neighbors = build_sequential_neighbors(images, m, chunk_size, overlap)
        return images, neighbors
    if strategy == "exif_time":
        times: Dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(read_exif_time, str(Path(images_dir) / name)): name for name in images}
            for fut in as_completed(futs):
                ts = fut.result()
                if ts is not None:
                    times[futs[fut]] = ts
        if times:
            images = _time_order_with_fallback(images, times)
        m = int(params.get("m", 8))
        neighbors = build_sequential_neighbors(images, m, chunk_size, overlap)
        return images, neighbors
    if strategy == "gps":
        radius = float(params.get("radius", 150.0))
        max_degree = int(params.get("max_degree", 20))
        fallback_m = int(params.get("fallback_m", 6))
        gps = {}
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(read_exif_gps, str(Path(images_dir) / name)): name for name in images}
            for fut in as_completed(futs):
                coords = fut.result()
                if coords:
                    gps[futs[fut]] = coords
        neighbors = build_gps_neighbors(images, gps, radius, max_degree, fallback_m, chunk_size, overlap)
        return images, neighbors
    if strategy == "file" and user_neighbor_file:
        neighbors = parse_neighbor_file(user_neighbor_file)
        _ensure_connectivity(images, neighbors)
        return images, neighbors
    # Fallback: minimal sequential
    neighbors = build_sequential_neighbors(images, int(params.get("m", 4)), chunk_size, overlap)
    return images, neighbors


def neighbors_for_chunk(
    chunk: Sequence[str], global_neighbors: Dict[str, Set[str]]
) -> Dict[str, Set[str]]:
    subset = defaultdict(set)
    chunk_set = set(chunk)
    for img in chunk:
        for nb in global_neighbors.get(img, []):
            if nb in chunk_set:
                subset[img].add(nb)
    return subset
