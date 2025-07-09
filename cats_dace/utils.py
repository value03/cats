# Copyright (c) 2025, Scalable Parallel Computing Lab (SPCL), ETH Zurich, and
# the C.A.T.S. authors. All rights reserved.
import collections
import dataclasses
import numpy as np
from typing import List, Optional, Tuple, Union, Literal

from dace import SDFG
from dace.memlet import Memlet
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ControlFlowBlock, SDFGState
from dace.sdfg import nodes
from dace.subsets import Range

RWMode = Union[Literal['read'], Literal['write']]


class MemoryEvent:
    pass


@dataclasses.dataclass(frozen=True)
class DataAccessEvent(MemoryEvent):
    alloc_name: str
    data: str
    container_sdfg: SDFG
    sdfg: SDFG
    block: Optional[ControlFlowBlock]
    anode: Optional[nodes.AccessNode]
    edge: Optional[Union[MultiConnectorEdge[Memlet], Edge[InterstateEdge]]]
    subset: Range
    mode: RWMode
    conditional: bool = False


@dataclasses.dataclass(frozen=True)
class AllocationEvent(MemoryEvent):
    data: List[Tuple[str, int]]
    sdfg: SDFG
    scope: Union[nodes.EntryNode, SDFGState, SDFG]
    conditional: bool = False


@dataclasses.dataclass(frozen=True)
class DeallocationEvent(MemoryEvent):
    data: List[str]
    sdfg: SDFG
    scope: Union[nodes.EntryNode, SDFGState, SDFG]
    conditional: bool = False


@dataclasses.dataclass
class MemoryTimelineScope:
    label: str
    scope: Union[SDFG, ControlFlowBlock, nodes.EntryNode]
    children: List['MemoryTimelineScope']
    start_time: int = 0
    end_time: int = 0
    parent: Optional['MemoryTimelineScope'] = None


def construct_timeline_stack(timeline: List[MemoryEvent]) -> List[List[int]]:
    n_timesteps = len(timeline)
    container_dict = collections.defaultdict(lambda: [0] * n_timesteps)
    currently_allocated = collections.defaultdict(lambda: 0)
    for i, event in enumerate(timeline):
        if isinstance(event, AllocationEvent):
            for alloc in event.data:
                try:
                    currently_allocated[alloc[0]] = int(alloc[1])
                except ValueError:
                    ...
        elif isinstance(event, DeallocationEvent):
            for alloc in event.data:
                currently_allocated[alloc] = 0
        for k in currently_allocated.keys():
            container_dict[k][i] = currently_allocated[k]
    alloc_durations = []
    for k in container_dict.keys():
        dur = np.count_nonzero(container_dict[k])
        alloc_durations.append((k, dur))
    sorted_alloc_durations = sorted(alloc_durations,
                                    key=lambda item: item[1],
                                    reverse=True)

    stack: List[List[int]] = []
    for cont, _ in sorted_alloc_durations:
        stack.append(container_dict[cont])
    return stack


def timeline_get_max_footprint(timeline: List[MemoryEvent]) -> int:
    max_footprint = 0
    cur_footprint = 0
    allocated = {}
    for event in timeline:
        if isinstance(event, AllocationEvent):
            for container, bytes in event.data:
                allocated[container] = bytes
                cur_footprint += bytes
        elif isinstance(event, DeallocationEvent):
            for container in event.data:
                cur_footprint -= allocated[container]
                del allocated[container]
        max_footprint = max(max_footprint, cur_footprint)
    return max_footprint
