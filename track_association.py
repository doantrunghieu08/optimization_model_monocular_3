"""Which Slave track goes with the Master's track of a person: association.method in configs/pipeline.yml.

  oracle       (default, as before) each camera takes the tracks of person P from its own
               <pkl stem>_person_mapping.txt, written by preprocessing_data.label_persons from the GT:
               the identity across the two cameras is an oracle.
  track_assoc  GT-free: the Master keeps its tracks of P (its mapping only gives the GT label used to
               score, and never enters the fusion); the Slave track of a Master track m is the track
               that the track-assoc package (Hungarian on GVHMR rotations, no GT, no calibration)
               matched to m. The Slave's *_person_mapping.txt is not read: a mapping
               {matched Slave track: label of m} replaces it (compat.person_mapping_override).
               A Master track with no match leaves the Slave without that track, exactly as a person
               without a track in the Slave under oracle.

The matching itself is track-assoc's (https://github.com/bkhnk48/track-assoc, pinned in requirements.txt):
nothing of it is reimplemented here. Its file <store_dir>/v1/<camA>__<camB>.json is shared with the other
methods (Kineo, ...); store_dir null = track-assoc's default, <sequence>/exo/track_assoc for
<sequence>/exo/<cam>/<x>_wham/wham_<x>.pkl.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

METHODS = ("oracle", "track_assoc")


def association_cfg(cfg: dict) -> dict:
    """{"method", "store_dir"} from cfg["association"]; absent = oracle."""
    a = dict((cfg or {}).get("association") or {})
    method = str(a.get("method") or "oracle").strip().lower()
    if method not in METHODS:
        raise ValueError(f"association.method must be one of {METHODS}, got {a.get('method')!r}")
    store_dir = a.get("store_dir")
    return {"method": method, "store_dir": str(store_dir) if store_dir else None}


@dataclass
class SlaveAssignment:
    """The Slave side of one unit (person, Master, Slave) under track_assoc."""
    person: str
    master_tracks: list  # Master tracks labelled `person` by the Master's own mapping (GT label, scoring only)
    slave_tracks: list  # their matched Slave tracks, in the same order
    unmatched: list  # Master tracks of `person` that track-assoc matched to nothing in the Slave
    mapping: dict  # matched Slave track -> label of its Master track (replaces the Slave's mapping file)
    path: str = ""  # association file read or written
    created: bool = False  # True when this call computed it
    costs: dict = field(default_factory=dict)  # Slave track -> cost (deg) of its match


def assign_slave(master_pkl, master_cam: str, slave_pkl, slave_cam: str, person: str,
                 store_dir=None, cache: dict | None = None) -> SlaveAssignment:
    """Slave tracks of `person` for this pair under track_assoc.

    Camera names are the camera ids of the config (cam19, cam20, ...), never derived from file names.
    A file made from other GVHMR results raises track_assoc.StaleAssociationError: it is not recomputed.
    """
    from compat import normalize_person_name, parse_person_mapping
    from track_assoc import get_or_create

    target = normalize_person_name(person)
    # The Master's GT labels, read from its file (an override only ever replaces the Slave's).
    master_map = parse_person_mapping(master_pkl)
    assoc = get_or_create({master_cam: Path(master_pkl), slave_cam: Path(slave_pkl)}, store_dir, _cache=cache)
    match = assoc.match(master_cam, slave_cam)
    cost_of = {s["tracks"][slave_cam]: s.get("cost_deg") for s in assoc.subjects.values()}
    mapping = {match[m]: label for m, label in master_map.items() if m in match}
    master_tracks = [m for m, label in master_map.items() if label == target]
    slave_tracks = [match[m] for m in master_tracks if m in match]
    return SlaveAssignment(
        person=target,
        master_tracks=master_tracks,
        slave_tracks=slave_tracks,
        unmatched=[m for m in master_tracks if m not in match],
        mapping=mapping,
        path=str(assoc.path) if assoc.path else "",
        created=bool(assoc.created),
        costs={s: cost_of.get(s) for s in slave_tracks},
    )


def unit_fields(sa: SlaveAssignment | None) -> dict:
    """Columns recorded with every row of a unit (empty under oracle)."""
    if sa is None:
        return {}
    return {"assoc_method": "track_assoc",
            "assoc_master_tracks": "+".join(sa.master_tracks),
            "assoc_slave_tracks": "+".join(sa.slave_tracks),
            "assoc_unmatched": len(sa.unmatched)}
