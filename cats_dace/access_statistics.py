# Copyright (c) 2025, Scalable Parallel Computing Lab (SPCL), ETH Zurich, and
# the C.A.T.S. authors. All rights reserved.
import ast
import dataclasses
import json
import os
import warnings
from collections import defaultdict
from typing import (Any, Dict, Iterable, List, Literal, Optional, Set, Tuple,
                    Union)

import numpy as np
import sympy
from tqdm import tqdm

from dace import symbolic
from dace.data import (Array, ArrayView, ContainerArray, ContainerView, Data,
                       Scalar, Structure, StructureView)
from dace.dtypes import Language
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.sdfg import nodes as nodes
from dace.sdfg.analysis.cfg import blockorder_topological_sort
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.sdfg import SDFG, InterstateEdge
from dace.sdfg.state import (AbstractControlFlowRegion, ControlFlowBlock,
                             LoopRegion, SDFGState)
from dace.subsets import Range
from dace.symbolic import issymbolic, pystr_to_symbolic
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.pattern_matching import \
    PatternMatchAndApplyRepeated

RWMode = Union[Literal['read'], Literal['write']]


def _symbol_get_data_origin(sdfg: SDFG, symbol: str,
                            at: ControlFlowBlock) -> Optional[str]:
    if symbol in sdfg.arrays:
        return symbol

    origin = None
    origin_at = None
    for block in blockorder_topological_sort(sdfg,
                                             recursive=True,
                                             ignore_nonstate_blocks=False):
        if block is at:
            break

        if isinstance(block, LoopRegion):
            if block.loop_variable == symbol:
                origin = loop_analysis.get_init_assignment(block)
                origin_at = block
        iedges = block.parent_graph.in_edges(block)
        if len(iedges) > 1:
            warnings.warn('Irreducible control flow in SDFG ' + sdfg.name +
                          ' may lead to incorrect acces statistics')
        for iedge in iedges:
            if symbol in iedge.data.assignments:
                origin = iedge.data.assignments[symbol]
                origin_at = iedge.src

    if origin is not None:
        if origin in sdfg.arrays:
            return origin
        elif sdfg.parent_nsdfg_node and origin in sdfg.parent_nsdfg_node.symbol_mapping:
            return _symbol_get_data_origin(
                sdfg.parent_sdfg, sdfg.parent_nsdfg_node.symbol_mapping[origin],
                sdfg.parent)
        else:
            return _symbol_get_data_origin(sdfg, origin, origin_at)
    return None


class TaskletIndirectionSpotter(ast.NodeVisitor):

    def __init__(self, target_data: str, mode: RWMode, state: SDFGState,
                 tasklet: nodes.Tasklet, symbols: Set[str]) -> None:
        self.target_data = target_data
        self.mode = mode
        self.state = state
        self.tasklet = tasklet
        self.symbols = symbols

        self.indirect = False
        self.indirection_data = set()
        self.indirection_symbol = set()

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        node_name = astutils.rname(node)
        if node_name == self.target_data:
            for nnode in ast.walk(node.slice):
                if isinstance(
                        nnode,
                    (ast.Name, ast.Constant, ast.Subscript, ast.Attribute,
                     ast.Call, ast.FunctionDef, ast.keyword)):
                    slice_name = astutils.rname(nnode)
                    if slice_name in self.tasklet.in_connectors:
                        self.indirect = True
                        iedge = list(
                            self.state.in_edges_by_connector(
                                self.tasklet, slice_name))[0]
                        self.indirection_data.add(iedge.data.data)
                    elif slice_name in self.symbols:
                        data_origin = _symbol_get_data_origin(
                            self.state.sdfg, slice_name, self.state)
                        if data_origin is not None:
                            self.indirect = True
                            self.indirection_symbol.add(data_origin)
        return self.generic_visit(node)


@dataclasses.dataclass(frozen=True)
class AccessRecord:
    block: Optional[Union[SDFGState, AbstractControlFlowRegion]]
    anode: Optional[nodes.AccessNode]
    edge: Optional[Union[MultiConnectorEdge[Memlet], Edge[InterstateEdge]]]
    subset: Range
    through_data: Optional[str]
    mode: RWMode
    multiplier: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class _SerializeableAccessRecord:
    mode: RWMode
    at: Any
    block: Optional[str]
    anode: Optional[str]
    edge: Optional[str]
    multiplier: Optional[int]


@dataclasses.dataclass(frozen=True)
class _AccessTypeSubCategory:
    name: str
    n_accesses: int
    accesses: List[_SerializeableAccessRecord]


@dataclasses.dataclass(frozen=True)
class _DataContainerAccessStats:
    container: str
    n_total_accesses: int
    constant_accesses: List[_AccessTypeSubCategory]
    indirect_accesses: List[_AccessTypeSubCategory]
    linear_accesses: List[_AccessTypeSubCategory]
    strided_accesses: List[_AccessTypeSubCategory]


@dataclasses.dataclass(frozen=True)
class _CFGAccessStats:
    id: int
    name: str
    n_total_accesses: int
    accesses: List[_DataContainerAccessStats]


@dataclasses.dataclass(frozen=True)
class _AccessStatisticsT:
    all_cfg_stats: List[_CFGAccessStats]


class AccessStatistics:

    sdfg: SDFG

    scalar_accesses: Dict[int, Dict[str, List[AccessRecord]]] = defaultdict(
        lambda: defaultdict(list))
    opaque_structure_accesses: Dict[int, Dict[
        str, List[AccessRecord]]] = defaultdict(lambda: defaultdict(list))
    regular_array_accesses: Dict[int, Dict[
        str, List[AccessRecord]]] = defaultdict(lambda: defaultdict(list))
    ranged_array_accesses: Dict[int, Dict[
        str, List[AccessRecord]]] = defaultdict(lambda: defaultdict(list))

    _constant_accesses: Optional[Dict[int, Dict[str,
                                                List[AccessRecord]]]] = None
    _indirect_accesses: Optional[Dict[int, Dict[str,
                                                List[Tuple[AccessRecord,
                                                           Set[str]]]]]] = None
    _linear_accesses: Optional[Dict[int, Dict[str, List[AccessRecord]]]] = None
    _strided_accesses: Optional[Dict[int, Dict[str, List[AccessRecord]]]] = None

    _handled_accesses: Set[AccessRecord] = None

    _symbols: Dict[str, int] = {}
    _symbols_max_vals: Dict[str, int] = {}
    _symbol_dict: Dict[int, Dict[str, int]] = {}

    def __init__(self,
                 sdfg: SDFG,
                 symbols: Dict[str, int],
                 symbols_max_vals: Dict[str, int],
                 construct_only: bool = False,
                 per_cfr: bool = False,
                 aggregate_to_top_sdfg: bool = False):
        self.sdfg = sdfg
        self._accesses_collected = False
        self._per_cfr = per_cfr
        self._aggregate_to_top_sdfg = aggregate_to_top_sdfg
        self._handled_accesses = set()
        self._symbols = symbols
        self._symbols_max_vals = symbols_max_vals
        for k, v in self._symbols.items():
            self._symbol_dict[k] = v
        for k, v in self._symbols_max_vals.items():
            if k not in self._symbol_dict:
                self._symbol_dict[k] = v
        if not construct_only:
            self.calc_all_statistics()

    def _record_access(
            self,
            desc: Data,
            cfg_id: int,
            memlet: Memlet,
            mode: RWMode,
            sdfg: SDFG,
            block: Optional[Union[SDFGState, AbstractControlFlowRegion]] = None,
            data_node: Optional[nodes.AccessNode] = None,
            edge: Optional[Union[MultiConnectorEdge[Memlet],
                                 Edge[InterstateEdge]]] = None,
            multiplier: Optional[Union[symbolic.SymExpr, int]] = None) -> None:
        if multiplier is not None:
            if symbolic.issymbolic(multiplier):
                multiplier = multiplier.subs(self._symbols)
                if multiplier.is_Number:
                    multiplier = int(multiplier)
                else:
                    multiplier = multiplier.subs(self._symbols)
                    if multiplier.is_Number:
                        # TODO: make sure it's marekd that this is an overapproximation
                        multiplier = int(multiplier)
                    else:
                        warnings.warn(
                            'Unknown symbol in expression, make sure to provide '
                            + 'an approximation or exact value. Expression: "' +
                            str(multiplier) + '".')
                        multiplier = None
            if isinstance(multiplier, np.number):
                multiplier = int(multiplier)
        if isinstance(desc, Scalar) or (isinstance(desc, (Array, ArrayView))
                                        and desc.total_size == 1):
            access = AccessRecord(block, data_node, edge,
                                  Range.from_string('0'), None, mode,
                                  multiplier)
            self.scalar_accesses[cfg_id][memlet.data].append(access)
            self._handled_accesses.add(access)
        elif isinstance(desc, (Structure, StructureView)):
            access = AccessRecord(block, data_node, edge,
                                  Range.from_string('0'), None, mode,
                                  multiplier)
            self.opaque_structure_accesses[cfg_id][memlet.data].append(access)
            self._handled_accesses.add(access)
        else:
            if data_node is not None:
                use_other_subset = memlet.data != data_node.data and memlet.other_subset is not None
                access_subset = memlet.other_subset if use_other_subset else memlet.subset
            else:
                access_subset = memlet.subset
            access = AccessRecord(block, data_node, edge, access_subset, None,
                                  mode, multiplier)
            if access.subset.num_elements() == 1:
                self.regular_array_accesses[cfg_id][memlet.data].append(access)
            else:
                self.ranged_array_accesses[cfg_id][memlet.data].append(access)

    def _state_get_access_statistics(self, state: SDFGState, cfg_id: int):
        for dn in state.data_nodes():
            desc = dn.desc(state.sdfg)
            for iedge in state.in_edges(dn):
                if iedge.data.data:
                    multiplier = None
                    if iedge.data.volume != -1:
                        multiplier = iedge.data.volume
                        if state.executions != -1:
                            multiplier = multiplier * state.executions
                        else:
                            ...
                    else:
                        ...
                    for leaf in state.memlet_tree(iedge).leaves():
                        self._record_access(desc, cfg_id, leaf.data, 'write',
                                            state.sdfg, state, dn, leaf,
                                            multiplier)
            for oedge in state.out_edges(dn):
                if oedge.data.data:
                    multiplier = None
                    if oedge.data.volume != -1:
                        multiplier = oedge.data.volume
                        if state.executions != -1:
                            multiplier = multiplier * state.executions
                        else:
                            ...
                    else:
                        ...
                    for leaf in state.memlet_tree(oedge).leaves():
                        self._record_access(desc, cfg_id, leaf.data, 'read',
                                            state.sdfg, state, dn, leaf,
                                            multiplier)

    def _single_cfg_get_access_statistics(self, cfg_id: int,
                                          cfg_nodes: Iterable[ControlFlowBlock],
                                          cfg_edges: Iterable[
                                              Edge[InterstateEdge]],
                                          sdfg: SDFG) -> None:
        for block in cfg_nodes:
            if isinstance(block, SDFGState):
                self._state_get_access_statistics(block, cfg_id)
            elif isinstance(block, AbstractControlFlowRegion):
                multiplier = None
                if block.executions != -1:
                    multiplier = block.executions
                for read_memlet in block.get_meta_read_memlets():
                    desc = sdfg.arrays[read_memlet.data]
                    self._record_access(desc,
                                        cfg_id,
                                        read_memlet,
                                        'read',
                                        block.sdfg,
                                        block,
                                        multiplier=multiplier)
        for edge in cfg_edges:
            multiplier = None
            if edge.src.executions != -1:
                multiplier = edge.src.executions
            for edge_read_memlet in edge.data.get_read_memlets(sdfg.arrays):
                read_memlet: Memlet = edge_read_memlet
                desc = sdfg.arrays[read_memlet.data]
                self._record_access(desc, cfg_id, read_memlet, 'read',
                                    edge.src.sdfg, None, None, edge)

    def _single_sdfg_get_access_statistics(self, sdfg: SDFG) -> None:
        if self._per_cfr:
            for cfg in sdfg.all_control_flow_regions():
                self._single_cfg_get_access_statistics(cfg.cfg_id, cfg.nodes(),
                                                       cfg.edges(), sdfg)
        else:
            self._single_cfg_get_access_statistics(
                sdfg.cfg_id, list(sdfg.all_control_flow_blocks()),
                list(sdfg.all_interstate_edges()), sdfg)

    def _get_access_statistics_sdfg(self, sdfg: SDFG):
        for sd in sdfg.all_sdfgs_recursive():
            self._single_sdfg_get_access_statistics(sd)

    def collect_accesses(self):
        print('Collecting accesses')
        if self._aggregate_to_top_sdfg:
            if self._per_cfr:
                warnings.warn(
                    'Both per_cfr and aggregate_to_top_sdfg are set, but only one can be honored. '
                    + 'Aggregating to the top SDFG.')
            cfg_id = self.sdfg.cfg_id
            for sd in self.sdfg.all_sdfgs_recursive():
                self._single_cfg_get_access_statistics(
                    cfg_id, list(sd.all_control_flow_blocks()),
                    list(sd.all_interstate_edges()), sd)
        elif self._per_cfr:
            for sd in self.sdfg.all_sdfgs_recursive():
                for cfg in sd.all_control_flow_regions():
                    self._single_cfg_get_access_statistics(
                        cfg.cfg_id, cfg.nodes(), cfg.edges(), sd)
        else:
            for sd in self.sdfg.all_sdfgs_recursive():
                self._single_cfg_get_access_statistics(
                    sd.cfg_id, list(sd.all_control_flow_blocks()),
                    list(sd.all_interstate_edges()), sd)
        self._accesses_collected = True

    def _gather_constant_array_accesses(
            self,
            scalar_only: bool = True,
            exclude_nsdfg_args: bool = False) -> None:
        if not self._accesses_collected:
            self.collect_accesses()

        print('Collecting constant accesses')
        self._constant_accesses = defaultdict(lambda: defaultdict(list))

        constant_symbols_and_data = set()
        for const in self.sdfg.constants_prop.keys():
            constant_symbols_and_data.add(const)
        assigned_symbols = set()
        for edge in self.sdfg.all_interstate_edges():
            assigned_symbols.update(set(edge.data.assignments.keys()))
        for blk in self.sdfg.all_control_flow_regions():
            if isinstance(blk, LoopRegion) and blk.loop_variable:
                assigned_symbols.add(blk.loop_variable)
        for arg in self.sdfg.arglist():
            if arg in self.sdfg.symbols and arg not in assigned_symbols:
                constant_symbols_and_data.add(arg)
        for sym in self._symbols.keys():
            if sym not in assigned_symbols:
                constant_symbols_and_data.add(sym)

        for sd in self.sdfg.all_sdfgs_recursive():
            if self._aggregate_to_top_sdfg:
                cfg_id = self.sdfg.cfg_id
            else:
                cfg_id = sd.cfg_id
            repositories = [self.regular_array_accesses[cfg_id]]
            if not scalar_only:
                repositories.append(self.ranged_array_accesses[cfg_id])
            for data in sd.arrays.keys():
                for repository in repositories:
                    for access in repository[data]:
                        if access in self._handled_accesses:
                            continue

                        if exclude_nsdfg_args:
                            if access.subset.num_elements(
                            ) != 1 and access.edge is not None:
                                if ((access.mode == 'read' and isinstance(
                                        access.edge.dst, nodes.NestedSDFG)) or
                                    (access.mode == 'write' and isinstance(
                                        access.edge.src, nodes.NestedSDFG))):
                                    continue

                        const_only = True
                        for dim in range(access.subset.dims()):
                            rng = access.subset.ranges[dim]
                            rng_symbols = set()
                            rng_symbols |= rng[0].free_symbols
                            rng_symbols |= rng[1].free_symbols
                            rng_symbols |= rng[2].free_symbols
                            n_fsyms = len(rng_symbols)
                            if n_fsyms == 0 or all([
                                    str(fsym) in constant_symbols_and_data
                                    for fsym in rng_symbols
                            ]):
                                # This dimension is accessed with a constant offset.
                                pass
                            else:
                                const_only = False
                                break
                        if const_only:
                            self._constant_accesses[cfg_id][data].append(access)
                            self._handled_accesses.add(access)

    def _collect_surrounding_loop_variables(
            self, block: ControlFlowBlock) -> List[str]:
        pivot = block.parent_graph
        loop_vars = []
        while pivot is not None:
            if isinstance(pivot, SDFG):
                if pivot.parent is not None:
                    parent_state = pivot.parent
                    parent_node = pivot.parent_nsdfg_node
                    reverse_mapping = {}
                    for k, v in parent_node.symbol_mapping.items():
                        reverse_mapping[v] = k

                    for ivar in self._collect_surrounding_iterator_parameters(
                            parent_state, parent_node):
                        if ivar in reverse_mapping:
                            loop_vars.append(reverse_mapping[ivar])
                        else:
                            loop_vars.append(ivar)
                break
            elif isinstance(pivot, LoopRegion):
                if pivot.loop_variable is not None and pivot.loop_variable != '':
                    loop_vars.append(pivot.loop_variable)
            pivot = pivot.parent_graph

        return loop_vars

    def _collect_surrounding_scope_parameters(self, state: SDFGState,
                                              node: nodes.Node) -> List[str]:
        scope_dict = state.scope_dict()
        current_scope: nodes.EntryNode = scope_dict[node]
        params = []
        while current_scope:
            if isinstance(current_scope, nodes.ConsumeEntry):
                params.append(current_scope.consume.pe_index)
            elif isinstance(current_scope, nodes.MapEntry):
                for param in reversed(current_scope.map.params):
                    params.append(param)
            current_scope = scope_dict[current_scope]
        return params

    def _collect_surrounding_iterator_parameters(self, state: SDFGState,
                                                 node: nodes.Node) -> List[str]:
        iterator_params = self._collect_surrounding_scope_parameters(
            state, node)
        for l_param in self._collect_surrounding_loop_variables(state):
            iterator_params.append(l_param)
        return iterator_params

    def _gather_linear_and_strided_accesses(self) -> None:
        if not self._accesses_collected:
            self.collect_accesses()

        print('Collect linear and strided accesses')
        self._linear_accesses = defaultdict(lambda: defaultdict(list))
        self._strided_accesses = defaultdict(lambda: defaultdict(list))

        for sd in self.sdfg.all_sdfgs_recursive():
            if self._aggregate_to_top_sdfg:
                cfg_id = self.sdfg.cfg_id
            else:
                cfg_id = sd.cfg_id
            sdfg_accesses = self.regular_array_accesses[cfg_id]
            for data in sd.arrays.keys():
                if data not in sdfg_accesses:
                    continue

                desc: Union[Array, ArrayView, ContainerArray,
                            ContainerView] = sd.arrays[data]
                ndims = len(desc.shape)
                # Find contiguous memory dimensions for this data container.
                contiguous_dimensions = set()
                for i, stride in enumerate(desc.strides):
                    pivot_nsdfg_node = sd.parent_nsdfg_node
                    pivot_stride = stride
                    if symbolic.issymbolic(stride) and not stride.is_Number:
                        pivot_stride = str(pivot_stride)
                        while pivot_nsdfg_node is not None and pivot_stride in pivot_nsdfg_node.symbol_mapping:
                            pivot_stride = pivot_nsdfg_node.symbol_mapping[
                                pivot_stride]
                            try:
                                stride = int(pivot_stride)
                                break
                            except TypeError:
                                pivot_nsdfg_node = pivot_nsdfg_node.sdfg.parent_sdfg.parent_nsdfg_node
                    if stride == 1:
                        contiguous_dimensions.add(i)
                if len(contiguous_dimensions) == 0:
                    # There is no contiguous dimension, so this is always strided.
                    for access in sdfg_accesses[data]:
                        if access in self._handled_accesses:
                            continue
                        self._strided_accesses[cfg_id][data].append(access)
                        self._handled_accesses.add(access)
                else:
                    for access in sdfg_accesses[data]:
                        if access in self._handled_accesses:
                            continue
                        if access.subset.dims() != ndims:
                            # Validation should already catch this, but just in case we check here.
                            raise RuntimeError(
                                'Memlet access subset mismatches the data container size'
                            )

                        # Identify all the free symbols involved in this access.
                        access_symbols = set()
                        rng_symbols = []
                        for dim in range(access.subset.dims()):
                            rng = access.subset.ranges[dim]
                            dim_symbols = set()
                            dim_symbols |= rng[0].free_symbols
                            dim_symbols |= rng[1].free_symbols
                            dim_symbols |= rng[2].free_symbols
                            rng_symbols.append(dim_symbols)
                            access_symbols.update(dim_symbols)

                        # Identify surrounding map and loop parameters.
                        if access.block is not None and isinstance(
                                access.block, SDFGState):
                            target_node = access.edge.src if access.mode == 'write' else access.edge.dst
                            all_iterator_params = self._collect_surrounding_iterator_parameters(
                                access.block, target_node)
                        elif access.block is not None and isinstance(
                                access.block, AbstractControlFlowRegion):
                            all_iterator_params = self._collect_surrounding_loop_variables(
                                access.block)
                        else:
                            all_iterator_params = self._collect_surrounding_loop_variables(
                                access.edge.dst)
                        iterators = []
                        n_iterators_below = 0
                        for iterator in all_iterator_params:
                            iterator_sym = pystr_to_symbolic(iterator)
                            if iterator_sym in access_symbols:
                                iterators.append(iterator_sym)
                            elif len(iterators) == 0:
                                n_iterators_below += 1
                        fastest_changing_iterator = None
                        if len(iterators) > 0:
                            fastest_changing_iterator = iterators[0]
                        else:
                            # No iterator involved in this access, skip it.
                            continue

                        # Ensure that the access in the contiguous dimension is only a function of the fastest changing
                        # iterator (no other symbol), and that the fastest changing iterator does not occur in any other
                        # dimension of the access.
                        occurs_in_other_dimensions = False
                        for dim in range(access.subset.dims()):
                            if dim in contiguous_dimensions:
                                continue
                            if fastest_changing_iterator in rng_symbols[dim]:
                                occurs_in_other_dimensions = True
                                break
                        if occurs_in_other_dimensions:
                            # This is a strided access, since the fastest changing iterator occurs in a non-contiguous
                            # dimension.
                            self._strided_accesses[cfg_id][data].append(access)
                            self._handled_accesses.add(access)
                        else:
                            linear = True
                            for contiguous_dim in contiguous_dimensions:
                                if fastest_changing_iterator not in rng_symbols[
                                        contiguous_dim]:
                                    continue
                                if desc.shape[contiguous_dim] == 1:
                                    # Size 1 dimensions can be accessed with any expression and still be linear.
                                    continue

                                contiguous_subset = access.subset[
                                    contiguous_dim]
                                # Check that each expression in this access dimension's range is either a constant, or
                                # an expression which is a constant offset of the fastest changing iterator symbol.
                                # Anything else would indicate something more complex than a linear access.
                                for p_expr in contiguous_subset:
                                    expr: sympy.Basic = p_expr
                                    nexpr = expr
                                    if fastest_changing_iterator in expr.free_symbols:
                                        nexpr = expr - fastest_changing_iterator
                                    if not issymbolic(nexpr) or nexpr.is_Number:
                                        pass
                                    else:
                                        linear = False
                                        break
                                if not linear:
                                    break
                            if linear:
                                self._linear_accesses[cfg_id][data].append(
                                    access)
                                self._handled_accesses.add(access)
                            else:
                                self._strided_accesses[cfg_id][data].append(
                                    access)
                                self._handled_accesses.add(access)

    def _gather_indirect_accesses(self) -> None:
        # There are 4 cases of indirect accesses that need to be considered and checked:
        #   1. Indirection tasklets: In this case a tasklet consumes a range from an array and
        #      performs the indirection inside, based on a separate connector.
        #   2. Indirection tasklets with symbols: This is similar to case 1, but the indirection
        #      inside the tasklet is performed with a symbol, which originates from some data container.
        #   3. Indirection memlets: Here, the indirection is performed on a memlet. This is always
        #      using a symbol which originates from data, similar to case 2.
        #   4. Interstate edge indirection: Finally, the indirection may be performed on an interstate
        #      edge. This case is similar to case 3 in all other aspects.
        # TODO: There's a case 5: Map indirections (see SPMV sample)

        print('Collecting indirections')
        self._indirect_accesses = defaultdict(lambda: defaultdict(list))

        all_sdfgs = list(self.sdfg.all_sdfgs_recursive())
        for sd in tqdm(all_sdfgs, desc='SDFGs'):
            if self._aggregate_to_top_sdfg:
                cfg_id = self.sdfg.cfg_id
            else:
                cfg_id = sd.cfg_id
            for data in tqdm(set(sd.arrays.keys()), desc='Data descriptors'):
                #if data not in self.ranged_array_accesses[sd.cfg_id]:
                #    continue

                for access in self.ranged_array_accesses[cfg_id][data]:
                    if access in self._handled_accesses:
                        continue

                    if access.edge is not None and isinstance(
                            access.edge.data, Memlet):
                        target_node = access.edge.dst if access.mode == 'read' else access.edge.src
                        target_connector = access.edge.dst_conn if access.mode == 'read' else access.edge.src_conn
                        if isinstance(
                                target_node,
                                nodes.Tasklet) and target_connector is not None:
                            if target_node.code.language != Language.Python:
                                continue
                            # Possible case 1 or 2, check the tasklet for an
                            # indirection.
                            symbols = access.block.defined_symbols().keys()
                            spotter = TaskletIndirectionSpotter(
                                target_connector, access.mode, access.block,
                                target_node, symbols)
                            for stmt in target_node.code.code:
                                spotter.visit(stmt)

                            if spotter.indirect:
                                self._indirect_accesses[cfg_id][data].append(
                                    (access, spotter.indirection_data))
                                self._handled_accesses.add(access)

                # Check for cases 3 or 4:
                for accesses in [self.regular_array_accesses]:
                    for access in accesses[cfg_id][data]:
                        if access in self._handled_accesses:
                            continue

                        target_block = access.block if access.block is not None else access.edge.src
                        handled = False
                        for rng in access.subset.ranges:
                            for part in rng:
                                if issymbolic(part):
                                    for sym in part.free_symbols:
                                        data_origin = _symbol_get_data_origin(
                                            sd, sym, target_block)
                                        if data_origin is not None:
                                            self._indirect_accesses[cfg_id][
                                                data].append(
                                                    (access, data_origin))
                                            self._handled_accesses.add(access)
                                            handled = True
                                            break
                                    if handled:
                                        break
                            if handled:
                                break

    def _aggregate_statistics(self) -> _AccessStatisticsT:
        all_sdfg_stats = []
        for sd in self.sdfg.all_sdfgs_recursive():
            if self._aggregate_to_top_sdfg:
                sdfg_id = self.sdfg.cfg_id
            else:
                sdfg_id = sd.cfg_id
            n_sdfg_accesses = 0
            sdfg_accesses_list = []
            for data in sd.arrays.keys():
                n_container_acceses = 0

                linear_accesses = []
                n_linear = 0
                for access in self._linear_accesses[sdfg_id][data]:
                    block_id = access.block.guid if access.block is not None else None
                    anode_id = access.anode.guid if access.anode is not None else None
                    edge_id = access.edge.data.guid if access.edge is not None else None
                    multiplier = int(
                        access.multiplier
                    ) if access.multiplier is not None else None
                    linear_accesses.append(
                        _SerializeableAccessRecord(access.mode,
                                                   access.subset.to_json(),
                                                   block_id, anode_id, edge_id,
                                                   multiplier))
                    if multiplier != None:
                        n_linear += multiplier
                    else:
                        n_linear += 1
                n_container_acceses += n_linear
                linear_accesses_cats = [
                    _AccessTypeSubCategory('i', int(n_linear), linear_accesses)
                ]

                strided_accesses = []
                n_strided = 0
                for access in self._strided_accesses[sdfg_id][data]:
                    block_id = access.block.guid if access.block is not None else None
                    anode_id = access.anode.guid if access.anode is not None else None
                    edge_id = access.edge.data.guid if access.edge is not None else None
                    multiplier = int(
                        access.multiplier
                    ) if access.multiplier is not None else None
                    strided_accesses.append(
                        _SerializeableAccessRecord(access.mode,
                                                   access.subset.to_json(),
                                                   block_id, anode_id, edge_id,
                                                   multiplier))
                    if multiplier != None:
                        n_strided += multiplier
                    else:
                        n_strided += 1
                n_container_acceses += n_strided
                strided_accesses_cats = [
                    _AccessTypeSubCategory('c*i', int(n_strided),
                                           strided_accesses)
                ]

                n_const = 0
                const_accesses_cats = []
                aggr_const_accesses = defaultdict(lambda: [0, []])
                for access in self._constant_accesses[sdfg_id][data]:
                    subs_str = str(access.subset)
                    block_id = access.block.guid if access.block is not None else None
                    anode_id = access.anode.guid if access.anode is not None else None
                    edge_id = access.edge.data.guid if access.edge is not None else None
                    multiplier = int(
                        access.multiplier
                    ) if access.multiplier is not None else None
                    aggr_const_accesses[subs_str][1].append(
                        _SerializeableAccessRecord(access.mode,
                                                   access.subset.to_json(),
                                                   block_id, anode_id, edge_id,
                                                   multiplier))
                    if multiplier != None:
                        n_const += multiplier
                        aggr_const_accesses[subs_str][0] += multiplier
                    else:
                        n_const += 1
                        aggr_const_accesses[subs_str][0] += 1
                for const_cat in aggr_const_accesses.keys():
                    n_cat_accesses, cat_accesses = aggr_const_accesses[
                        const_cat]
                    const_accesses_cats.append(
                        _AccessTypeSubCategory(const_cat, int(n_cat_accesses),
                                               cat_accesses))
                n_container_acceses += n_const

                n_indir = 0
                indir_accesses_cats = []
                aggr_indir_accesses = defaultdict(lambda: [0, []])
                for access, indir_data in self._indirect_accesses[sdfg_id][
                        data]:
                    if len(indir_data) > 1:
                        ...
                    indir_cont = list(indir_data)[0]
                    block_id = access.block.guid if access.block is not None else None
                    anode_id = access.anode.guid if access.anode is not None else None
                    edge_id = access.edge.data.guid if access.edge is not None else None
                    multiplier = int(
                        access.multiplier
                    ) if access.multiplier is not None else None
                    aggr_indir_accesses[indir_cont][1].append(
                        _SerializeableAccessRecord(access.mode,
                                                   access.subset.to_json(),
                                                   block_id, anode_id, edge_id,
                                                   multiplier))
                    if multiplier != None:
                        n_indir += multiplier
                        aggr_indir_accesses[indir_cont][0] += multiplier
                    else:
                        n_indir += 1
                        aggr_indir_accesses[indir_cont][0] += 1
                for indir_cat in aggr_indir_accesses.keys():
                    n_cat_accesses, cat_accesses = aggr_indir_accesses[
                        indir_cat]
                    indir_accesses_cats.append(
                        _AccessTypeSubCategory(indir_cat, int(n_cat_accesses),
                                               cat_accesses))
                n_container_acceses += n_indir

                if n_container_acceses > 0:
                    sdfg_accesses_list.append(
                        _DataContainerAccessStats(data,
                                                  int(n_container_acceses),
                                                  const_accesses_cats,
                                                  indir_accesses_cats,
                                                  linear_accesses_cats,
                                                  strided_accesses_cats))

                n_sdfg_accesses += n_container_acceses

            if n_sdfg_accesses > 0:
                all_sdfg_stats.append(
                    _CFGAccessStats(sdfg_id, sd.name, n_sdfg_accesses,
                                    sdfg_accesses_list))

        return _AccessStatisticsT(all_sdfg_stats)

    def calc_all_statistics(self) -> None:
        self._handled_accesses = set()
        self.collect_accesses()
        self._gather_constant_array_accesses()
        self._gather_indirect_accesses()
        self._gather_linear_and_strided_accesses()

    def save_statistics(self, path: str) -> None:
        serializeable_hist = dataclasses.asdict(self._aggregate_statistics())

        with open(path, 'w') as fp:
            json.dump(serializeable_hist, fp, indent=2)


def get_access_stats(base_path: str,
                     sdfg_name: str,
                     symbols: Optional[Dict[str, int]] = None,
                     symbols_max_vals: Optional[Dict[str, int]] = None,
                     extension: str = 'sdfgz',
                     include_map_expansion: bool = True):
    if symbols is None:
        symbols = {}
    if symbols_max_vals is None:
        symbols_max_vals = {}
    sdfg_path = os.path.join(base_path, sdfg_name + '.' + extension)
    save_path = os.path.join(base_path, sdfg_name + '.access_stats.json')
    sdfg = SDFG.from_file(sdfg_path)
    if include_map_expansion:
        PatternMatchAndApplyRepeated([MapExpansion()]).apply_pass(sdfg, {})
    analyzer = AccessStatistics(sdfg,
                                symbols,
                                symbols_max_vals,
                                construct_only=True,
                                aggregate_to_top_sdfg=False)
    analyzer.calc_all_statistics()
    analyzer.save_statistics(save_path)

    # Verify no accesses were left unaccounted for.
    for sd in sdfg.all_sdfgs_recursive():
        if analyzer._aggregate_to_top_sdfg:
            cfg_id = sdfg.cfg_id
        else:
            cfg_id = sd.cfg_id
        for data in analyzer.regular_array_accesses[cfg_id].keys():
            for access in analyzer.regular_array_accesses[cfg_id][data]:
                if access not in analyzer._handled_accesses:
                    print('Unhandled: ', access)
