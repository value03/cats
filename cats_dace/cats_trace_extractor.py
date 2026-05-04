# Copyright (c) 2025, Scalable Parallel Computing Lab (SPCL), ETH Zurich, and
# the C.A.T.S. authors. All rights reserved.
import collections
import copy
import json
import os
import re
import warnings
from typing import (TYPE_CHECKING, Any, DefaultDict, Dict, List, Optional, Set,
                    Tuple, Union)

from dace.codegen.prettycode import CodeIOStream
from dace.codegen.targets import cpp
from dace.sdfg.type_inference import infer_expr_type
import numpy as np

import dace
from dace import data, dtypes, symbolic
from dace.cli import progress
from dace.memlet import Memlet
from dace.sdfg import infer_types, nodes
from dace.sdfg import scope as sdscope
from dace.sdfg import utils
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.sdfg import SDFG, InterstateEdge
from dace.sdfg.state import (AbstractControlFlowRegion, ControlFlowBlock,
                             ControlFlowRegion, LoopRegion, SDFGState)
from dace.subsets import Range
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.analysis import StateReachability

from cats_dace.utils import (RWMode, AllocationEvent, DataAccessEvent,
                             DeallocationEvent, MemoryEvent,
                             MemoryTimelineScope)
from cats_dace.codegen import control_flow as cflow
from cats_dace.codegen.targets import cpu

if TYPE_CHECKING:
    from dace.codegen.target import TargetCodeGenerator


class CATSTraceExtractor():

    def __init__(self,
                 sdfg: SDFG,
                 symbol_dict: Dict[symbolic.symbol, Any],
                 symbol_max_vals: Dict[symbolic.symbol, Any],
                 with_symbols: bool = False,
                 transients_only: bool = False,
                 f2dace: bool = False):
        from dace.codegen.dispatcher import TargetDispatcher
        self.with_symbols = with_symbols
        self._f2dace = f2dace

        sdfg.fill_scope_connectors()
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg)
        sdfg.expand_library_nodes()
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg)

        self._has_had_write = set()
        self.symbol_dict = symbol_dict
        self.symbol_max_vals = symbol_max_vals
        self.allocated_containers = collections.OrderedDict()
        self.event_time = 0
        self.current_scope_cftree: Optional[MemoryTimelineScope] = None
        self._root_scope_cftree: Optional[MemoryTimelineScope] = None
        self.current_scope: Optional[MemoryTimelineScope] = None
        self._root_scope: Optional[MemoryTimelineScope] = None
        self._root_access_timeline: List[MemoryEvent] = []
        self._current_timeline_target = self._root_access_timeline
        self.unique_allocation_names = set()
        self.region_map: Dict[ControlFlowRegion, List[int]] = dict()
        self.region_stack = []
        self._transients_only = transients_only

        self._dispatcher = TargetDispatcher(self)
        self._dispatcher.register_state_dispatcher(self)
        self.statestruct: List[str] = []
        self.environments: List[Any] = []
        self.targets: Set[TargetCodeGenerator] = set()
        self.to_allocate: DefaultDict[Union[SDFG, SDFGState, nodes.EntryNode],
                                      List[Tuple[SDFG, Optional[SDFGState],
                                                 Optional[nodes.AccessNode],
                                                 bool, bool, bool]]] = \
                                                    collections.defaultdict(
                                                        list)
        self.where_allocated: Dict[Tuple[SDFG, str], SDFG] = {}
        self.fsyms: Dict[int, Set[str]] = {}
        self._symbols_and_constants: Dict[int, Set[str]] = {}
        fsyms = self.free_symbols(sdfg)
        self.arglist = sdfg.arglist(scalars_only=False, free_symbols=fsyms)

        # resolve all symbols and constants
        # first handle root
        sdfg.reset_cfg_list()
        self._symbols_and_constants[sdfg.cfg_id] = sdfg.free_symbols.union(
            sdfg.constants_prop.keys())
        # then recurse
        for nested, state in sdfg.all_nodes_recursive():
            if isinstance(nested, nodes.NestedSDFG):
                assert isinstance(state, SDFGState)

                nsdfg = nested.sdfg

                # found a new nested sdfg: resolve symbols and constants
                result = nsdfg.free_symbols.union(nsdfg.constants_prop.keys())

                parent_constants = self._symbols_and_constants[
                    nsdfg.parent_sdfg.cfg_id]
                result |= parent_constants

                # check for constant inputs
                for edge in state.in_edges(nested):
                    if edge.data.data in parent_constants:
                        # this edge is constant => propagate to nested sdfg
                        result.add(edge.dst_conn)

                self._symbols_and_constants[nsdfg.cfg_id] = result

    # Cached fields
    def symbols_and_constants(self, sdfg: SDFG):
        return self._symbols_and_constants[sdfg.cfg_id]

    def free_symbols(self, obj: Any):
        k = id(obj)
        if k in self.fsyms:
            return self.fsyms[k]
        if hasattr(obj, 'used_symbols'):
            result = obj.used_symbols(all_symbols=False)
        else:
            result = obj.free_symbols
        self.fsyms[k] = result
        return result

    ##################################################################
    # Target registry

    @property
    def dispatcher(self):
        return self._dispatcher

    ##################################################################
    # Code generation

    def _find_allocated_container(self, container: str, sdfg: SDFG):
        desc = sdfg.arrays[container]
        alloc_name = str(sdfg.cfg_id) + '_' + cpp.ptr(container, desc, sdfg,
                                                      self)
        if alloc_name not in self.allocated_containers:
            if sdfg.parent_nsdfg_node is not None and sdfg.parent is not None:
                root_data = container
                if '.' in container:
                    root_data = container.split('.')[0]
                orig_data = None
                orig_data_node = None
                if root_data in sdfg.parent_nsdfg_node.in_connectors:
                    connected_edge = list(
                        sdfg.parent.in_edges_by_connector(
                            sdfg.parent_nsdfg_node, root_data))[0]
                    if connected_edge:
                        orig_data_node = connected_edge.src
                        orig_data = connected_edge.data.data
                elif root_data in sdfg.parent_nsdfg_node.out_connectors:
                    connected_edge = list(
                        sdfg.parent.out_edges_by_connector(
                            sdfg.parent_nsdfg_node, root_data))[0]
                    if connected_edge:
                        orig_data_node = connected_edge.dst
                        orig_data = connected_edge.data.data
                if orig_data is not None:
                    if isinstance(sdfg.parent_sdfg.arrays[orig_data],
                                  data.View):
                        if orig_data_node is not None:
                            orig_data = self._find_viewed_container(
                                orig_data, sdfg.parent_sdfg.sdfg, sdfg.parent,
                                orig_data_node)
                        else:
                            ...
                    true_origin, true_origin_sdfg = \
                        self._find_allocated_container(orig_data,
                                                       sdfg.parent_sdfg)
                    if '.' in container:
                        parts = container.split('.')
                        true_origin = true_origin + '.' + '.'.join(parts[1:])
                        return true_origin, true_origin_sdfg
                    else:
                        return true_origin, true_origin_sdfg
                else:
                    ...
            else:
                ...
        return container, sdfg

    def _find_viewed_container(self,
                               view: str,
                               sdfg: SDFG,
                               block: Optional[SDFGState] = None,
                               anode: Optional[nodes.AccessNode] = None) -> str:
        if block is not None and anode is not None:
            original_node = utils.get_last_view_node(block, anode)
            if original_node is not None:
                return original_node.data
            ...
        else:
            ...

    def register_access(self,
                        container: str,
                        sdfg: SDFG,
                        mode: RWMode,
                        subset: Range,
                        block: Optional[ControlFlowBlock] = None,
                        anode: Optional[nodes.AccessNode] = None,
                        edge: Optional[Union[MultiConnectorEdge[Memlet],
                                             Edge[InterstateEdge]]] = None):
        # Empty memlets (memlet.data is None) carry no data and represent
        # control-only edges (e.g. synchronisation between map scopes). They
        # have nothing to register against the access trace; skip them. This
        # path is hit by auto_optimize-produced nested SDFGs that propagate
        # views and leave some output memlets without a data field.
        if container is None:
            return
        if container in sdfg.constants_prop:
            # Accesses to constants can be skipped.
            # TODO: or should we still count them?
            return
        if self._transients_only and self._f2dace and isinstance(
                sdfg.arrays[container], data.View):
            return
        if (self._transients_only and sdfg.parent is None
                and sdfg.arrays[container].transient == False):
            return
        if isinstance(sdfg.arrays[container], data.View):
            resolved = self._find_viewed_container(container, sdfg, block,
                                                    anode)
            if resolved is None:
                # The view chain could not be resolved (auto_optimize-produced
                # nested SDFGs sometimes propagate view memlets whose
                # original-storage node is not reachable from the access
                # node). Skip the access rather than crashing the trace.
                return
            container = resolved
        origin_container, origin_sdfg = self._find_allocated_container(
            container, sdfg)
        desc = origin_sdfg.arrays[origin_container]
        alloc_name = str(origin_sdfg.cfg_id) + '_' + cpp.ptr(
            origin_container, desc, origin_sdfg, self)
        record = DataAccessEvent(alloc_name, origin_container, origin_sdfg,
                                 sdfg, block, anode, edge, subset, mode)
        if mode == 'read':
            if (alloc_name not in self._has_had_write
                    and origin_sdfg.arrays[origin_container].transient):
                if re.match(r'^\d+___pystate', alloc_name) is None:
                    print('Oh oh:', alloc_name, block, anode, edge, subset)
        else:
            self._has_had_write.add(alloc_name)
        self.access_timeline.append(record)
        self.event_time += 1

    def set_timeline_target(self, target: List[MemoryEvent]) -> None:
        self._current_timeline_target = target

    @property
    def access_timeline(self) -> List[MemoryEvent]:
        return self._current_timeline_target

    @property
    def root_access_timeline(self) -> List[MemoryEvent]:
        return self._root_access_timeline

    def generate_state(self,
                       sdfg: SDFG,
                       cfg: ControlFlowRegion,
                       state: SDFGState,
                       function_stream: CodeIOStream,
                       callsite_stream: CodeIOStream,
                       generate_state_footer: bool = True):
        sid = state.block_id
        self.allocate_arrays_in_scope(cfg, state)

        #####################
        # Create dataflow graph for state's children.

        # DFG to code scheme: Only generate code for nodes whose all
        # dependencies have been executed (topological sort).
        # For different connected components, run them concurrently.

        components = dace.sdfg.concurrent_subgraphs(state)

        if len(components) <= 1:
            self._dispatcher.dispatch_subgraph(sdfg,
                                               cfg,
                                               state,
                                               sid,
                                               function_stream,
                                               callsite_stream,
                                               skip_entry_node=False)
        else:
            for c in components:
                self._dispatcher.dispatch_subgraph(sdfg,
                                                   cfg,
                                                   c,
                                                   sid,
                                                   function_stream,
                                                   callsite_stream,
                                                   skip_entry_node=False)

        if generate_state_footer:
            self.deallocate_arrays_in_scope(state.parent_graph, state)

    def generate_states(self, sdfg: SDFG, global_stream: CodeIOStream,
                        callsite_stream: CodeIOStream) -> Set[SDFGState]:
        states_generated = set()

        opbar = progress.OptionalProgressBar(
            len(sdfg.states()), title=f'Generating code (SDFG {sdfg.cfg_id})')

        # Create closure + function for state dispatcher
        def dispatch_state(state: SDFGState) -> str:
            self._dispatcher.dispatch_state(state, global_stream,
                                            callsite_stream)
            opbar.next()
            states_generated.add(state)  # For sanity check
            return ''

        cft = cflow.structured_control_flow_tree_with_regions(
            sdfg, dispatch_state)
        cpp = cft.as_cpp(self, sdfg.symbols)

        opbar.done()

        return states_generated

    def _get_schedule(
            self, scope: Union[nodes.EntryNode, SDFGState,
                               SDFG]) -> dtypes.ScheduleType:
        TOP_SCHEDULE = dtypes.ScheduleType.Sequential
        if scope is None:
            return TOP_SCHEDULE
        elif isinstance(scope, nodes.EntryNode):
            return scope.schedule
        elif isinstance(scope, (SDFGState, SDFG)):
            sdfg: SDFG = (scope if isinstance(scope, SDFG) else scope.parent)
            if sdfg.parent_nsdfg_node is None:
                return TOP_SCHEDULE

            # Go one SDFG up
            pstate = sdfg.parent
            pscope = pstate.entry_node(sdfg.parent_nsdfg_node)
            if pscope is not None:
                return self._get_schedule(pscope)
            return self._get_schedule(pstate)
        else:
            raise TypeError

    def _can_allocate(self, sdfg: SDFG, state: SDFGState, desc: data.Data,
                      scope: Union[nodes.EntryNode, SDFGState, SDFG]) -> bool:
        schedule = self._get_schedule(scope)
        # if not dtypes.can_allocate(desc.storage, schedule):
        #     return False
        if dtypes.can_allocate(desc.storage, schedule):
            return True

        # Check for device-level memory recursively
        node = scope if isinstance(scope, nodes.EntryNode) else None
        cstate = scope if isinstance(scope, SDFGState) else state
        csdfg = scope if isinstance(scope, SDFG) else sdfg

        if desc.storage in dtypes.FPGA_STORAGES:
            return sdscope.is_devicelevel_fpga(csdfg, cstate, node)
        elif desc.storage in dtypes.GPU_STORAGES:
            return sdscope.is_devicelevel_gpu(csdfg, cstate, node)

        return False

    def determine_allocation_lifetime(self, top_sdfg: SDFG):
        '''
        Determines where (at which scope/state/SDFG) each data descriptor will
        be allocated/deallocated.

        :param top_sdfg: The top-level SDFG to determine for.
        '''
        # Gather shared transients, free symbols, and first/last appearance
        shared_transients = {}
        fsyms = {}
        reachability = StateReachability().apply_pass(top_sdfg, {})
        access_instances: Dict[int, Dict[str,
                                         List[Tuple[SDFGState,
                                                    nodes.AccessNode]]]] = {}
        for sdfg in top_sdfg.all_sdfgs_recursive():
            shared_transients[sdfg.cfg_id] = sdfg.shared_transients(
                check_toplevel=False, include_nested_data=True)
            fsyms[sdfg.cfg_id] = self.symbols_and_constants(sdfg)

            #############################################
            # Look for all states in which a scope-allocated array is used in
            instances: Dict[str, List[Tuple[SDFGState, nodes.AccessNode]]] = \
                collections.defaultdict(lambda: [])
            array_names = sdfg.arrays.keys()
            # Iterate topologically to get state-order
            for block in cfg_analysis.blockorder_topological_sort(
                    sdfg, ignore_nonstate_blocks=False):
                if isinstance(block, SDFGState):
                    for node in block.data_nodes():
                        if node.data not in array_names:
                            continue
                        instances[node.data].append((block, node))
                elif isinstance(block, AbstractControlFlowRegion):
                    block_fsyms = block.used_symbols(all_symbols=True,
                                                     with_contents=False)
                    for block_array in block_fsyms & array_names:
                        instances[block_array].append(
                            (block, nodes.AccessNode(block_array)))

                # Look in the surrounding edges for usage
                edge_fsyms: Set[str] = set()
                for e in block.parent_graph.all_edges(block):
                    edge_fsyms |= e.data.free_symbols
                for edge_array in edge_fsyms & array_names:
                    instances[edge_array].append(
                        (block, nodes.AccessNode(edge_array)))
            #############################################

            access_instances[sdfg.cfg_id] = instances

        for sdfg, name, desc in top_sdfg.arrays_recursive(
                include_nested_data=True):
            # NOTE: Assuming here that all Structure members share
            # transient/storage/lifetime properties.
            # TODO: Study what is needed in the DaCe stack to ensure this
            # assumption is correct.
            top_desc = sdfg.arrays[name.split('.')[0]]
            top_transient = top_desc.transient
            top_storage = top_desc.storage
            top_lifetime = top_desc.lifetime
            if not top_transient:
                continue
            if name in sdfg.constants_prop:
                # Constants do not need to be allocated
                continue

            # NOTE: In the code below we infer where a transient should be
            # declared, allocated, and deallocated. The information is stored
            # in the `to_allocate` dictionary. The key of each entry is the
            # scope where one of the above actions must occur, while the value
            # is a tuple containing the following information:
            # 1. The SDFG object that containts the transient.
            # 2. The State id where the action should (approx.) take place.
            # 3. The Access Node id of the transient in the above State.
            # 4. True if declaration should take place, otherwise False.
            # 5. True if allocation should take place, otherwise False.
            # 6. True if deallocation should take place, otherwise False.

            first_state_instance, first_node_instance = \
                access_instances[sdfg.cfg_id].get(name, [(None, None)])[0]
            last_state_instance, last_node_instance = \
                access_instances[sdfg.cfg_id].get(name, [(None, None)])[-1]

            # Cases
            if top_lifetime in (dtypes.AllocationLifetime.Persistent,
                                dtypes.AllocationLifetime.External):
                # Persistent memory is allocated in initialization code and
                # exists in the library state structure

                # If unused, skip
                if first_node_instance is None:
                    continue

                definition = desc.as_arg(name=f'__{sdfg.cfg_id}_{name}') + ';'

                if top_storage != dtypes.StorageType.CPU_ThreadLocal:
                    self.statestruct.append(definition)

                self.to_allocate[top_sdfg].append(
                    (sdfg, first_state_instance, first_node_instance, True,
                     True, True))
                self.where_allocated[(sdfg, name)] = top_sdfg
                continue
            elif top_lifetime is dtypes.AllocationLifetime.Global:
                # Global memory is allocated in the beginning of the program
                # exists in the library state structure (to be passed along
                # to the right SDFG)

                # If unused, skip
                if first_node_instance is None:
                    continue

                definition = desc.as_arg(name=f'__{sdfg.cfg_id}_{name}') + ';'
                self.statestruct.append(definition)

                self.to_allocate[top_sdfg].append(
                    (sdfg, first_state_instance, first_node_instance, True,
                     True, True))
                self.where_allocated[(sdfg, name)] = top_sdfg
                continue

            # The rest of the cases change the starting scope we attempt to
            # allocate from, since the descriptors may only be allocated higher
            # in the hierarchy (e.g., in the case of GPU global memory inside
            # a kernel).
            alloc_scope: Union[nodes.EntryNode, SDFGState, SDFG] = None
            alloc_state: SDFGState = None
            if (name in shared_transients[sdfg.cfg_id]
                    or top_lifetime is dtypes.AllocationLifetime.SDFG):
                # SDFG descriptors are allocated in the beginning of their SDFG
                alloc_scope = sdfg
                if first_state_instance is not None:
                    alloc_state = first_state_instance
                # If unused, skip
                if first_node_instance is None:
                    continue
            elif top_lifetime == dtypes.AllocationLifetime.State:
                # State memory is either allocated in the beginning of the
                # containing state or the SDFG (if used in more than one state)
                curstate: SDFGState = None
                multistate = False
                for state in sdfg.states():
                    if any(n.data == name for n in state.data_nodes()):
                        if curstate is not None:
                            multistate = True
                            break
                        curstate = state
                if multistate:
                    alloc_scope = sdfg
                else:
                    alloc_scope = curstate
                    alloc_state = curstate
            elif top_lifetime == dtypes.AllocationLifetime.Scope:
                # Scope memory (default) is either allocated in the innermost
                # scope (e.g., Map, Consume) it is used in (i.e., greatest
                # common denominator), or in the SDFG if used in multiple states
                curscope: Union[nodes.EntryNode, SDFGState] = None
                curstate: SDFGState = None
                multistate = False

                # Does the array appear in inter-state edges or loop /
                # conditional block conditions etc.?
                for isedge in sdfg.all_interstate_edges():
                    if name in self.free_symbols(isedge.data):
                        multistate = True
                for cfg in sdfg.all_control_flow_regions():
                    block_syms = cfg.used_symbols(all_symbols=True,
                                                  with_contents=False)
                    if name in block_syms:
                        multistate = True

                for state in sdfg.states():
                    if multistate:
                        break
                    sdict = state.scope_dict()
                    for node in state.nodes():
                        if not isinstance(node, nodes.AccessNode):
                            continue
                        if node.root_data != name:
                            continue

                        # If already found in another state, set scope to SDFG
                        if curstate is not None and curstate != state:
                            multistate = True
                            break
                        curstate = state

                        # Current scope (or state object if top-level)
                        scope = sdict[node] or state
                        if curscope is None:
                            curscope = scope
                            continue
                        # States always win
                        if isinstance(scope, SDFGState):
                            curscope = scope
                            continue
                        # Lower/Higher/Disjoint scopes: find common denominator
                        if isinstance(curscope, SDFGState):
                            if scope in curscope.nodes():
                                continue
                        curscope = sdscope.common_parent_scope(
                            sdict, scope, curscope)

                    if multistate:
                        break

                if multistate:
                    alloc_scope = sdfg
                else:
                    alloc_scope = curscope
                    alloc_state = curstate
            else:
                raise TypeError('Unrecognized allocation lifetime "%s"' %
                                desc.lifetime)

            if alloc_scope is None:  # No allocation necessary
                continue

            # If descriptor cannot be allocated in this scope, traverse up the
            # scope tree until it is possible
            cursdfg = sdfg
            curstate = alloc_state
            curscope = alloc_scope
            while not self._can_allocate(cursdfg, curstate, desc, curscope):
                if curscope is None:
                    break
                if isinstance(curscope, nodes.EntryNode):
                    # Go one scope up
                    curscope = curstate.entry_node(curscope)
                    if curscope is None:
                        curscope = curstate
                elif isinstance(curscope, (SDFGState, SDFG)):
                    cursdfg: SDFG = (curscope if isinstance(curscope, SDFG) else
                                     curscope.parent)
                    # Go one SDFG up
                    if cursdfg.parent_nsdfg_node is None:
                        curscope = None
                        curstate = None
                        cursdfg = None
                    else:
                        curstate = cursdfg.parent
                        curscope = curstate.entry_node(
                            cursdfg.parent_nsdfg_node)
                        cursdfg = cursdfg.parent_sdfg
                else:
                    raise TypeError

            if curscope is None:
                curscope = top_sdfg

            # Check if Array/View is dependent on non-free SDFG symbols
            # NOTE: Tuple is (SDFG, State, Node, declare, allocate, deallocate)
            fsymbols = fsyms[sdfg.cfg_id]
            if (not isinstance(curscope, nodes.EntryNode)
                    and utils.is_nonfree_sym_dependent(
                        first_node_instance, desc, first_state_instance,
                        fsymbols)):
                # Allocate in first State, deallocate in last State
                if first_state_instance != last_state_instance:
                    # If any state is not reachable from first state, find
                    # common denominators in the form of
                    # dominator and postdominator.
                    instances: List[Tuple[SDFGState, nodes.AccessNode]] = \
                        access_instances[sdfg.cfg_id][name]

                    # A view gets "allocated" everywhere it appears
                    if isinstance(desc, data.View):
                        for s, n in instances:
                            self.to_allocate[s].append(
                                (sdfg, s, n, False, True, False))
                            self.to_allocate[s].append(
                                (sdfg, s, n, False, False, True))
                        self.where_allocated[(sdfg, name)] = cursdfg
                        continue

                    if any(inst not in reachability[sdfg.cfg_id]
                           [first_state_instance] for inst in instances):
                        first_state_instance, last_state_instance = \
                            _get_dominator_and_postdominator(sdfg, instances,
                                                             self._f2dace)
                        # Declare in SDFG scope
                        # NOTE: Even if we declare the data at a common
                        # dominator, we keep the first and last node
                        # instances. This is especially needed for Views which
                        # require both the SDFGState and the AccessNode.
                        self.to_allocate[curscope].append(
                            (sdfg, None, nodes.AccessNode(name), True, False,
                             False))
                    else:
                        self.to_allocate[curscope].append(
                            (sdfg, first_state_instance, first_node_instance,
                             True, False, False))

                    curscope = first_state_instance
                    self.to_allocate[curscope].append(
                        (sdfg, first_state_instance, first_node_instance, False,
                         True, False))
                    curscope = last_state_instance
                    self.to_allocate[curscope].append(
                        (sdfg, last_state_instance, last_node_instance, False,
                         False, True))
                else:
                    curscope = first_state_instance
                    self.to_allocate[curscope].append(
                        (sdfg, first_state_instance, first_node_instance, True,
                         True, True))
            else:
                self.to_allocate[curscope].append(
                    (sdfg, first_state_instance, first_node_instance, True,
                     True, True))
            if isinstance(curscope, SDFG):
                self.where_allocated[(sdfg, name)] = curscope
            else:
                self.where_allocated[(sdfg, name)] = cursdfg

    def _allocate_desc(self, name: str, sdfg: SDFG) -> Tuple[str, int]:
        desc = sdfg.arrays[name]
        if self._transients_only and sdfg.parent is None and desc.transient == False:
            return '', 0
        alloc_name = str(sdfg.cfg_id) + '_' + cpp.ptr(name, desc, sdfg, self)
        #alloc_name = cpp.ptr(name, desc, sdfg, self)
        if isinstance(desc, data.View):
            return alloc_name, 0
        elif isinstance(desc, data.Structure):
            arrsize_bytes = desc.dtype.base_type.bytes
        else:
            arrsize = desc.total_size
            arrsize_bytes = None
            if not isinstance(desc.dtype, dtypes.opaque):
                arrsize_bytes = arrsize * desc.dtype.bytes
            else:
                warnings.warn('This is not handled properly')
        if symbolic.issymbolic(arrsize_bytes):
            arrsize_bytes = arrsize_bytes.subs(self.symbol_dict)
            if arrsize_bytes.is_Number:
                arrsize_bytes = int(arrsize_bytes)
            else:
                arrsize_bytes = arrsize_bytes.subs(self.symbol_max_vals)
                if arrsize_bytes.is_Number:
                    arrsize_bytes = int(arrsize_bytes)
                    # TODO: make sure it's marked that this is an overapproximation
                else:
                    warnings.warn(
                        'Unknown symbol in expression, make sure to provide ' +
                        'an approximation or exact value. Expression: "' +
                        str(arrsize_bytes) + '".')
                    arrsize_bytes = 0
        else:
            arrsize_bytes = int(arrsize_bytes)
        #self.allocated_containers[alloc_name] = arrsize_bytes
        self.allocated_containers[alloc_name] = arrsize_bytes
        self.unique_allocation_names.add(alloc_name)
        return alloc_name, arrsize_bytes

    def _allocate_symbol(self, symname: str, stype: dtypes.typeclass,
                         sdfg: SDFG):
        alloc_name = str(sdfg.cfg_id) + '_' + symname
        self.allocated_containers[alloc_name] = stype.bytes

    def _deallocate_symbol(self, symname: str, stype: dtypes.typeclass,
                           sdfg: SDFG):
        alloc_name = str(sdfg.cfg_id) + '_' + symname
        del self.allocated_containers[alloc_name]

    def allocate_arrays_in_scope(self,
                                 cfg: ControlFlowRegion,
                                 scope: Union[nodes.EntryNode, SDFGState, SDFG],
                                 state_id: Optional[int] = None) -> None:
        ''' Dispatches allocation of all arrays in the given scope. '''

        all_allocations = []
        for tsdfg, _, node, _, allocate, _ in self.to_allocate[scope]:
            if allocate:
                alloc_name, alloc_bytes = self._allocate_desc(node.data, tsdfg)
                if alloc_bytes > 0:
                    all_allocations.append((alloc_name, alloc_bytes))

        if isinstance(scope, SDFG):
            label = 'SDFG (' + scope.label + ')'
        elif isinstance(scope, nodes.EntryNode):
            label = 'Parallel Loop'
        else:
            label = 'State (' + scope.label + ')'
        if label is not None:
            new_scope = MemoryTimelineScope(label,
                                            scope, [],
                                            start_time=self.event_time,
                                            parent=self.current_scope)
            new_scope_cftree = MemoryTimelineScope(
                label,
                scope, [],
                start_time=self.event_time,
                parent=self.current_scope_cftree)

        if len(all_allocations) > 0:
            self.access_timeline.append(
                AllocationEvent(all_allocations, cfg.sdfg, scope))
            if new_scope is not None:
                if self.current_scope is not None:
                    self.current_scope.children.append(new_scope)
                self.current_scope = new_scope
                if self._root_scope is None:
                    self._root_scope = new_scope

        if new_scope_cftree is not None:
            if self.current_scope_cftree is not None:
                self.current_scope_cftree.children.append(new_scope_cftree)
            self.current_scope_cftree = new_scope_cftree
            if self._root_scope_cftree is None:
                self._root_scope_cftree = new_scope_cftree

        slice_bytes = []
        total_bytes = 0
        for _, v in self.allocated_containers.items():
            slice_bytes.append(v)
            total_bytes += v
        region_trace = []

        state = None
        if isinstance(scope, SDFGState):
            state = scope
        elif isinstance(scope, nodes.EntryNode):
            assert state_id is not None
            state = cfg.node(state_id)
        if state is not None:
            if state in self.region_map:
                self.region_map[state].append(total_bytes)
            else:
                self.region_map[state] = [total_bytes]

        pivot = cfg
        while pivot is not None:
            reg_name = pivot.label
            if reg_name.startswith('lulesh_dace_'):
                reg_name = reg_name[12:]
            if isinstance(pivot, SDFG):
                region_trace.append(reg_name)

            # Ensure the footprint is accounted for in the parent region.
            if pivot in self.region_map:
                self.region_map[pivot].append(total_bytes)
            else:
                self.region_map[pivot] = [total_bytes]

            # Walk up.
            if isinstance(pivot, SDFG):
                if pivot.parent is not None:
                    pivot = pivot.parent.parent_graph
                else:
                    pivot = None
            else:
                pivot = pivot.parent_graph
        self.region_stack.append(list(reversed(region_trace)))

    def deallocate_arrays_in_scope(self, cfg: ControlFlowRegion,
                                   scope: Union[nodes.EntryNode, SDFGState,
                                                SDFG]):
        ''' Dispatches deallocation of all arrays in the given scope. '''
        all_deallocs = []
        for tsdfg, _, node, _, _, deallocate in self.to_allocate[scope]:
            if deallocate:
                desc = node.desc(tsdfg)
                if self._transients_only and tsdfg.parent is None and desc.transient == False:
                    continue
                if isinstance(desc, data.View):
                    continue
                #alloc_name = cpp.ptr(node.data, desc, tsdfg, self)
                alloc_name = str(tsdfg.cfg_id) + '_' + cpp.ptr(
                    node.data, desc, tsdfg, self)
                del self.allocated_containers[alloc_name]
                all_deallocs.append(alloc_name)
        if len(all_deallocs) > 0:
            self.access_timeline.append(
                DeallocationEvent(all_deallocs, cfg.sdfg, scope))

            self.current_scope.end_time = self.event_time
            self.current_scope = self.current_scope.parent

        self.current_scope_cftree.end_time = self.event_time
        self.current_scope_cftree = self.current_scope_cftree.parent

        slice_bytes = []
        total_bytes = 0
        for _, v in self.allocated_containers.items():
            slice_bytes.append(v)
            total_bytes += v

        region_trace = []
        pivot = cfg
        while pivot is not None:
            reg_name = pivot.label
            if reg_name.startswith('lulesh_dace_'):
                reg_name = reg_name[12:]
            if isinstance(pivot, SDFG):
                region_trace.append(reg_name)

            # Ensure the footprint is accounted for in the parent region.
            if pivot in self.region_map:
                self.region_map[pivot].append(total_bytes)
            else:
                self.region_map[pivot] = [total_bytes]

            # Walk up.
            if isinstance(pivot, SDFG):
                if pivot.parent is not None:
                    pivot = pivot.parent.parent_graph
                else:
                    pivot = None
            else:
                pivot = pivot.parent_graph
        self.region_stack.append(list(reversed(region_trace)))

    def generate_timeline(self,
                          sdfg: SDFG,
                          schedule: Optional[dtypes.ScheduleType],
                          cfg_id: str = "") -> None:
        from dace.codegen import dispatcher as disp

        if len(cfg_id) == 0 and sdfg.cfg_id != 0:
            cfg_id = '_%d' % sdfg.cfg_id

        global_stream = CodeIOStream()
        callsite_stream = CodeIOStream()

        is_top_level = sdfg.parent is None

        # Analyze allocation lifetime of SDFG and all nested SDFGs
        if is_top_level:
            self.determine_allocation_lifetime(sdfg)

            # "Allocate" everything non-transient
            allocated_top_level = []
            for aname in sdfg.arrays.keys():
                if not sdfg.arrays[aname].transient:
                    alloc_name, alloc_bytes = self._allocate_desc(aname, sdfg)
                    if alloc_bytes > 0:
                        allocated_top_level.append((alloc_name, alloc_bytes))
            if len(allocated_top_level) > 0:
                self.access_timeline.append(
                    AllocationEvent(allocated_top_level, sdfg, sdfg))

            footprint_bytes = 0
            for v in self.allocated_containers.values():
                footprint_bytes += v

        # Generate code
        ###########################

        # Keep track of allocated variables
        allocated = set()

        # Add symbol mappings to allocated variables
        if sdfg.parent_nsdfg_node is not None:
            allocated |= sdfg.parent_nsdfg_node.symbol_mapping.keys()

        # Allocate inter-state variables
        global_symbols = copy.deepcopy(sdfg.symbols)
        global_symbols.update({
            aname: arr.dtype
            for aname, arr in sdfg.arrays.items()
        })
        interstate_symbols = {}
        for cfr in sdfg.all_control_flow_regions():
            for e in cfr.dfs_edges(cfr.start_block):
                symbols = e.data.new_symbols(sdfg, global_symbols)
                # Inferred symbols only take precedence if global symbol not defined or None
                symbols = {
                    k:
                    v if (k not in global_symbols or global_symbols[k] is None)
                    else global_symbols[k]
                    for k, v in symbols.items()
                }
                interstate_symbols.update(symbols)
                global_symbols.update(symbols)

            if isinstance(
                    cfr, LoopRegion
            ) and cfr.loop_variable is not None and cfr.init_statement is not None:
                if not cfr.loop_variable in interstate_symbols:
                    if cfr.loop_variable in global_symbols:
                        interstate_symbols[cfr.loop_variable] = global_symbols[
                            cfr.loop_variable]
                    else:
                        l_end = loop_analysis.get_loop_end(cfr)
                        l_start = loop_analysis.get_init_assignment(cfr)
                        l_step = loop_analysis.get_loop_stride(cfr)
                        sym_type = dtypes.result_type_of(
                            infer_expr_type(l_start, global_symbols),
                            infer_expr_type(l_step, global_symbols),
                            infer_expr_type(l_end, global_symbols))
                        interstate_symbols[cfr.loop_variable] = sym_type
                if not cfr.loop_variable in global_symbols:
                    global_symbols[cfr.loop_variable] = interstate_symbols[
                        cfr.loop_variable]

        if self.with_symbols:
            for isvarName, isvarType in interstate_symbols.items():
                if isvarType is None:
                    raise TypeError(
                        f'Type inference failed for symbol {isvarName}')
                self._allocate_symbol(isvarName, isvarType, sdfg)
        self.allocate_arrays_in_scope(sdfg, sdfg)

        #######################################################################
        # Generate actual program body

        states_generated = self.generate_states(sdfg, global_stream,
                                                callsite_stream)

        #######################################################################

        # Sanity check
        if len(states_generated) != len(sdfg.states()):
            raise RuntimeError(
                "Not all states were generated in SDFG {}!"
                "\n  Generated: {}\n  Missing: {}".format(
                    sdfg.label, [s.label for s in states_generated],
                    [s.label for s in (set(sdfg.states()) - states_generated)]))

        if self.with_symbols:
            for isvarName, isvarType in interstate_symbols.items():
                if isvarType is None:
                    raise TypeError(
                        f'Type inference failed for symbol {isvarName}')
                self._deallocate_symbol(isvarName, isvarType, sdfg)
        self.deallocate_arrays_in_scope(sdfg, sdfg)


def _get_dominator_and_postdominator(sdfg: SDFG,
                                     accesses: List[Tuple[SDFGState,
                                                          nodes.AccessNode]],
                                     f2dace: bool = False):
    '''
    Gets the closest common dominator and post-dominator for a list of states.
    Used for determining allocation of data used in branched states.
    '''
    alldoms: Dict[ControlFlowBlock,
                  Set[ControlFlowBlock]] = collections.defaultdict(
                      lambda: set())
    allpostdoms: Dict[ControlFlowBlock,
                      Set[ControlFlowBlock]] = collections.defaultdict(
                          lambda: set())
    idom: Dict[ControlFlowRegion, Dict[ControlFlowBlock, ControlFlowBlock]] = {}
    ipostdom: Dict[ControlFlowRegion, Dict[ControlFlowBlock,
                                           ControlFlowBlock]] = {}
    if f2dace:
        utils.get_control_flow_block_dominators_f2dace(sdfg, idom, alldoms,
                                                       ipostdom, allpostdoms)
    else:
        utils.get_control_flow_block_dominators(sdfg, idom, alldoms, ipostdom,
                                                allpostdoms)

    states = [a for a, _ in accesses]
    data_name = accesses[0][1].data

    # All dominators and postdominators include the states themselves
    for state in states:
        alldoms[state].add(state)
        allpostdoms[state].add(state)

    start_state = states[0]
    while any(start_state not in alldoms[n] for n in states):
        if idom[start_state] is start_state:
            raise NotImplementedError(
                f'Could not find an appropriate dominator for allocation of "{data_name}"'
            )
        start_state = idom[start_state]

    end_state = states[-1]
    while any(end_state not in allpostdoms[n] for n in states):
        if ipostdom[end_state] is end_state:
            raise NotImplementedError(
                f'Could not find an appropriate post-dominator for deallocation of "{data_name}"'
            )
        end_state = ipostdom[end_state]

    # TODO(later): If any of the symbols were not yet defined, or have changed
    # afterwards, fail

    return start_state, end_state


def _get_codegen_targets(sdfg: SDFG, frame: CATSTraceExtractor):
    '''
    Queries all code generation targets in this SDFG and all nested SDFGs,
    as well as instrumentation providers, and stores them in the frame code
    generator.
    '''
    disp = frame._dispatcher
    for node, parent in sdfg.all_nodes_recursive():
        # Query nodes and scopes
        if isinstance(node, SDFGState):
            frame.targets.add(disp.get_state_dispatcher(node.sdfg, node))
        elif isinstance(node, dace.nodes.EntryNode):
            frame.targets.add(disp.get_scope_dispatcher(node.schedule))
        elif isinstance(node, dace.nodes.Node):
            state: SDFGState = parent
            nsdfg = state.parent
            frame.targets.add(disp.get_node_dispatcher(nsdfg, state, node))

        # Array allocation
        if isinstance(node, dace.nodes.AccessNode):
            state: SDFGState = parent
            nsdfg = state.parent
            desc = node.desc(nsdfg)
            frame.targets.add(disp.get_array_dispatcher(desc.storage))

        # Copies and memlets - via access nodes and tasklets
        # To avoid duplicate checks, only look at outgoing edges of access nodes
        # and tasklets
        if isinstance(node, (dace.nodes.AccessNode, dace.nodes.Tasklet)):
            state: SDFGState = parent
            for e in state.out_edges(node):
                if e.data.is_empty():
                    continue
                mtree = state.memlet_tree(e)
                if mtree.downwards:
                    # Rooted at src_node
                    for leaf_e in mtree.leaves():
                        dst_node = leaf_e.dst
                        if leaf_e.data.is_empty():
                            continue
                        tgt = disp.get_copy_dispatcher(node, dst_node, leaf_e,
                                                       state.parent, state)
                        if tgt is not None:
                            frame.targets.add(tgt)
                else:
                    # Rooted at dst_node
                    dst_node = mtree.root().edge.dst
                    tgt = disp.get_copy_dispatcher(node, dst_node, e,
                                                   state.parent, state)
                    if tgt is not None:
                        frame.targets.add(tgt)


def scope_to_dict(scope: MemoryTimelineScope) -> Dict[str, Any]:
    return {
        'label': scope.label,
        'scope': scope.scope.guid,
        'children': [scope_to_dict(x) for x in scope.children],
        'start_time': scope.start_time,
        'end_time': scope.end_time,
    }


def construct_timeline(sdfg_path: str,
                       sdfg_filename: str,
                       savepath: str,
                       symbols: Dict[str, int],
                       symbol_max_vals: Dict[str, int],
                       transients_only: bool = False,
                       f2dace: bool = False,
                       sdfg: Optional[SDFG] = None):
    if sdfg is None:
        sdfg = SDFG.from_file(os.path.join(sdfg_path, sdfg_filename))

    generator = CATSTraceExtractor(sdfg,
                                   symbols,
                                   symbol_max_vals,
                                   transients_only=transients_only,
                                   f2dace=f2dace)
    default_target = cpu.CPUCodeGen
    targets = {'cpu': default_target(generator, sdfg)}
    _get_codegen_targets(sdfg, generator)
    generator.generate_timeline(sdfg, None)

    timeline_file = os.path.join(savepath,
                                 sdfg_filename.split('.')[0] + '_trace.cats')
    serial_timeline = {
        'events': [],
        'scopes': [scope_to_dict(generator._root_scope)],
        'cftree': [scope_to_dict(generator._root_scope_cftree)],
    }
    for event in generator.access_timeline:
        if isinstance(event, AllocationEvent):
            serial_timeline['events'].append({
                'type': 'AllocationEvent',
                'data': event.data,
                'sdfg': event.sdfg.cfg_id,
                'scope': event.scope.guid,
                'conditional': event.conditional,
            })
        elif isinstance(event, DeallocationEvent):
            serial_timeline['events'].append({
                'type': 'DeallocationEvent',
                'data': event.data,
                'sdfg': event.sdfg.cfg_id,
                'scope': event.scope.guid,
                'conditional': event.conditional,
            })
        elif isinstance(event, DataAccessEvent):
            serial_timeline['events'].append({
                'type':
                'DataAccessEvent',
                'alloc_name':
                event.alloc_name,
                'data':
                event.data,
                'container_sdfg':
                event.container_sdfg.cfg_id,
                'sdfg':
                event.sdfg.cfg_id,
                'block':
                None if event.block is None else event.block.guid,
                'anode':
                None if event.anode is None else event.anode.guid,
                'edge':
                None if event.edge is None else event.edge.data.guid,
                'subset':
                event.subset.to_json() if event.subset is not None else None,
                'mode':
                event.mode,
                'conditional':
                event.conditional,
            })
    with open(timeline_file, 'w', encoding='utf8') as handle:
        json.dump(serial_timeline, handle, sort_keys=True, indent=2)

    max_footprint_per_region = dict()
    for reg, vals in generator.region_map.items():
        assert reg.guid is not None
        if isinstance(reg, SDFGState):
            # For SDFG states, go over nodes to check for nested SDFGs,
            # appending the sizes of their main CFG to the state's sizes.
            for nd in reg.nodes():
                if isinstance(nd, nodes.NestedSDFG):
                    assert nd.sdfg in generator.region_map
                    vals.extend(generator.region_map[nd.sdfg])
        max_footprint_per_region[reg.guid] = str(np.max(vals))
    max_footprint_file = os.path.join(
        savepath,
        sdfg_filename.split('.')[0] + '.footprint.json')
    with open(max_footprint_file, 'w', encoding='utf8') as handle:
        json.dump(max_footprint_per_region, handle, sort_keys=True, indent=2)
