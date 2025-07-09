# Copyright (c) 2025, Scalable Parallel Computing Lab (SPCL), ETH Zurich, and
# the C.A.T.S. authors. All rights reserved.
import dataclasses
from collections import defaultdict
from copy import deepcopy
import json
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple, Union
import uuid

from dace import subsets
from dace.memlet import Memlet
from dace.sdfg import nodes as sdnd
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.sdfg_to_tree import as_schedule_tree
from dace.sdfg.sdfg import SDFG, NestedDict, memlets_in_ast
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.subsets import Range, Subset, SubsetUnion
from dace.transformation.passes.analysis import loop_analysis


@dataclasses.dataclass
class _CFBlock:
    type: Literal['Block'] = dataclasses.field(default='Block',
                                               init=False,
                                               repr=False)
    parent: Optional[Union['_CFSequence',
                           '_CFConditional']] = dataclasses.field(default=None,
                                                                  init=False,
                                                                  repr=False)
    guid: str = dataclasses.field(default_factory=lambda: str(uuid.uuid4()),
                                  init=False,
                                  repr=False)
    label: str
    inputs: Dict[str, Tuple[Memlet, List['_CFBlock']]]
    outputs: Dict[str, Tuple[Memlet, List['_CFBlock']]]

    def __repr__(self):
        return f'_CFBlock({self.guid})'


@dataclasses.dataclass
class _CFBasicBlock(_CFBlock):
    type: Literal['BasicBlock'] = dataclasses.field(default='BasicBlock',
                                                    init=False,
                                                    repr=False)

    def __repr__(self):
        return f'BasicBlock({self.guid})'


@dataclasses.dataclass
class _CFSequence(_CFBlock):
    type: Literal['Sequence'] = dataclasses.field(default='Sequence',
                                                  init=False,
                                                  repr=False)
    children: List[_CFBlock]

    def __repr__(self):
        return f'CFSequence({self.guid})'


@dataclasses.dataclass
class _CFLoop(_CFSequence):
    parallel: bool
    cond: str
    itvar: Optional[str]
    init: Optional[str]
    update: Optional[str]
    nexec: Optional[str]
    ranges: Optional[str]
    type: Literal['Loop'] = dataclasses.field(default='Loop',
                                              init=False,
                                              repr=False)
    loop: Optional[LoopRegion] = dataclasses.field(default=None,
                                                   init=False,
                                                   repr=False)

    def __repr__(self):
        if self.parallel:
            return f'Parallel Loop({self.guid})'
        else:
            return f'Loop({self.guid})'


@dataclasses.dataclass
class _CFConditional(_CFBlock):
    type: Literal['Conditional'] = dataclasses.field(default='Conditional',
                                                     init=False,
                                                     repr=False)
    branches: List[Tuple[str, _CFSequence]]
    conditional: Optional[ConditionalBlock] = dataclasses.field(default=None,
                                                                init=False,
                                                                repr=False)

    def __repr__(self):
        return f'Conditional({self.guid})'


class ControlFlowOverview:

    sdfg: SDFG
    symbols_and_arrays: Dict[int, Dict[str, Any]]
    nsdfg_mapping: Dict[int, Dict[str, Tuple[str, Optional[Range]]]]
    cf_tree: List[_CFBlock]
    _precise: bool

    def __init__(self, sdfg: SDFG, precise: bool = True):
        self.sdfg = sdfg
        self.symbols_and_arrays = defaultdict(lambda: NestedDict())
        self.nsdfg_mapping = defaultdict(lambda: {})
        self.cf_tree = []
        self._precise = precise

    def construct_basic_block(
            self, block_nodes: List[tn.ScheduleTreeNode]) -> _CFBasicBlock:
        block_reads: Dict[str, Set[Memlet]] = defaultdict(set)
        block_writes: Dict[str, Set[Memlet]] = defaultdict(set)
        views_dict: Dict[str, Tuple[str, Memlet]] = {}
        for node in block_nodes:
            if isinstance(node, tn.AssignNode):
                for read in node.edge.get_read_memlets(
                        self.symbols_and_arrays[node.sdfg.cfg_id]):
                    if read.data in views_dict:
                        ...
                    elif read.data in self.nsdfg_mapping[node.sdfg.cfg_id]:
                        ...
                    for write in block_writes[read.data]:
                        if write.subset.covers_precise(read.subset):
                            break
                    else:
                        block_reads[read.data].add(read)
                block_writes[node.name].add(Memlet.simple(node.name, '0'))
            elif isinstance(node, tn.TaskletNode):
                for read in node.in_memlets.values():
                    read_subset = read.subset
                    read_data = read.data
                    if read.data in views_dict:
                        view_subs: Range = views_dict[read.data][1].src_subset
                        if view_subs.dims() < read.subset.dims():
                            read_subset = deepcopy(read.subset)
                            read_subset.squeeze(view_subs)
                        else:
                            read_subset = read.subset.offset_new(view_subs,
                                                                 negative=False)
                        read_data = views_dict[read.data][0]
                    elif read.data in self.nsdfg_mapping[node.sdfg.cfg_id]:
                        if self.nsdfg_mapping[node.sdfg.cfg_id][
                                read.data][0][1] is None:
                            read_data = self.nsdfg_mapping[node.sdfg.cfg_id][
                                read.data][0][0]
                        else:
                            ...
                    for write in block_writes[read_data]:
                        if write.subset.covers_precise(read_subset):
                            break
                    else:
                        nread = deepcopy(read)
                        nread.data = read_data
                        nread.subset = read_subset
                        block_reads[read_data].add(nread)
                for write in node.out_memlets.values():
                    write_data = write.data
                    write_subset = write.subset
                    if write.data in views_dict:
                        view_subs: Range = views_dict[write.data][1].dst_subset
                        if view_subs.dims() < write.subset.dims():
                            write_subset = deepcopy(write.subset)
                            write_subset.squeeze(view_subs)
                        else:
                            write_subset = write.subset.offset_new(
                                view_subs, negative=False)
                        write_data = views_dict[write.data][0]
                    elif write.data in self.nsdfg_mapping[node.sdfg.cfg_id]:
                        if self.nsdfg_mapping[node.sdfg.cfg_id][
                                write.data][0][1] is None:
                            write_data = self.nsdfg_mapping[node.sdfg.cfg_id][
                                write.data][0][0]
                        else:
                            ...
                    nwrite = deepcopy(write)
                    nwrite.data = write_data
                    nwrite.subset = write_subset
                    block_writes[write.data].add(nwrite)
            elif isinstance(node, tn.CopyNode):
                if node.memlet.data in views_dict:
                    ...
                elif node.memlet.data in self.nsdfg_mapping[node.sdfg.cfg_id]:
                    ...

                write_data = node.target
                if node.target in views_dict:
                    ...
                elif node.target in self.nsdfg_mapping[node.sdfg.cfg_id]:
                    if self.nsdfg_mapping[node.sdfg.cfg_id][
                            node.target][0][1] is None:
                        write_data = self.nsdfg_mapping[node.sdfg.cfg_id][
                            node.target][0][0]
                    else:
                        ...
                read_subset = (node.memlet.src_subset
                               if node.memlet.src_subset is not None else
                               Range.from_array(self.symbols_and_arrays[
                                   node.sdfg.cfg_id][node.memlet.data]))
                write_subset = (
                    node.memlet.dst_subset
                    if node.memlet.dst_subset is not None else Range.from_array(
                        self.symbols_and_arrays[node.sdfg.cfg_id][write_data]))
                for write in block_writes[node.memlet.data]:
                    if write.subset.covers_precise(read_subset):
                        break
                else:
                    block_reads[node.memlet.data].add(node.memlet)
                block_writes[write_data].add(
                    Memlet(data=write_data,
                           subset=write_subset,
                           volume=node.memlet.volume,
                           dynamic=node.memlet.dynamic))
            elif isinstance(node, tn.ViewNode):
                views_dict[node.target] = (node.source, node.memlet)
            elif isinstance(node, tn.GotoNode):
                if node.target is None:
                    continue
                else:
                    ...
            else:
                ...
        inputs: Dict[str, Tuple[Memlet, List[str]]] = {}
        outputs: Dict[str, Tuple[Memlet, List[str]]] = {}
        for k in block_reads:
            if len(block_reads[k]) > 1:
                summary_subset = SubsetUnion()
                for mlet in block_reads[k]:
                    summary_subset.union(mlet.subset)
                summary_memlet = Memlet(data=k, subset=summary_subset)
            elif len(block_reads[k]) == 1:
                summary_memlet = list(block_reads[k])[0]
            else:
                continue
            inputs[k] = [summary_memlet, []]
        for k in block_writes:
            if len(block_writes[k]) > 1:
                summary_subset = SubsetUnion()
                for mlet in block_writes[k]:
                    summary_subset.union(mlet.subset)
                summary_memlet = Memlet(data=k, subset=summary_subset)
            elif len(block_writes[k]) == 1:
                summary_memlet = list(block_writes[k])[0]
            else:
                continue
            outputs[k] = [summary_memlet, []]
        return _CFBasicBlock('Basic Block', inputs, outputs)

    def get_scope_node_inputs_outputs(
        self, cfr: ControlFlowRegion
    ) -> Tuple[Dict[str, Tuple[Memlet, List[str]]], Dict[str, Tuple[
            Memlet, List[str]]]]:
        scope_inputs: Dict[str, Tuple[Memlet, List[str]]] = {}
        scope_outputs: Dict[str, Tuple[Memlet, List[str]]] = {}
        for k, v in cfr.certain_reads.items():
            if k in scope_inputs:
                new_subset = SubsetUnion(scope_inputs[k][0].subset)
                new_subset.union(v.subset)
                scope_inputs[k][0].subset = new_subset
            else:
                scope_inputs[k] = [Memlet(data=k, subset=v.subset), []]
        for k, v in cfr.possible_reads.items():
            if k not in cfr.certain_reads or not cfr.certain_reads[
                    k].subset.covers_precise(v.subset):
                if k in scope_inputs:
                    new_subset = SubsetUnion(scope_inputs[k][0].subset)
                    new_subset.union(v.subset)
                    scope_inputs[k][0].subset = new_subset
                else:
                    scope_inputs[k] = [Memlet(data=k, subset=v.subset), []]
        for k, v in cfr.certain_writes.items():
            if k in scope_outputs:
                new_subset = SubsetUnion(scope_outputs[k][0].subset)
                new_subset.union(v.subset)
                scope_outputs[k][0].subset = new_subset
            else:
                scope_outputs[k] = [Memlet(data=k, subset=v.subset), []]
        for k, v in cfr.possible_writes.items():
            if k not in cfr.certain_writes or not cfr.certain_writes[
                    k].subset.covers_precise(v.subset):
                if k in scope_outputs:
                    new_subset = SubsetUnion(scope_outputs[k][0].subset)
                    new_subset.union(v.subset)
                    scope_outputs[k][0].subset = new_subset
                else:
                    scope_outputs[k] = [Memlet(data=k, subset=v.subset), []]
        return scope_inputs, scope_outputs

    def traverse_scope(self, scope: tn.ScheduleTreeScope,
                       sequence: _CFSequence) -> None:
        sequence.children = []
        basic_block_nodes = None
        skip_indices = []
        n_children = len(scope.children)
        for i, node in enumerate(scope.children):
            if i in skip_indices:
                continue
            if not isinstance(node, tn.ScheduleTreeScope):
                if basic_block_nodes is None:
                    basic_block_nodes = []
                basic_block_nodes.append(node)
            else:
                if basic_block_nodes is not None:
                    basic_block = self.construct_basic_block(basic_block_nodes)
                    basic_block.parent = sequence
                    sequence.children.append(basic_block)
                    basic_block_nodes = None

                if isinstance(node, tn.GeneralLoopScope):
                    loop = node.header.loop
                    init_assignment = loop.init_statement.as_string if loop.init_statement is not None else None
                    update_assignment = loop.update_statement.as_string if loop.update_statement is not None else None
                    nexec = str(loop.executions
                                ) if loop.executions is not None else None

                    scope_inputs, scope_outputs = self.get_scope_node_inputs_outputs(
                        loop)

                    l_start = loop_analysis.get_init_assignment(loop)
                    l_stride = loop_analysis.get_loop_stride(loop)
                    l_end = loop_analysis.get_loop_end(loop)
                    l_range = None
                    if l_start is not None and l_stride is not None and l_end is not None:
                        if l_stride != 1:
                            l_range = f'[{l_start}:{l_end}]'
                        else:
                            l_range = f'[{l_start}:{l_end};{l_stride}]'
                    scope_node = _CFLoop(loop.label, scope_inputs,
                                         scope_outputs, [], False,
                                         loop.loop_condition.as_string,
                                         loop.loop_variable, init_assignment,
                                         update_assignment, nexec, l_range)
                    scope_node.loop = loop
                    self.traverse_scope(node, scope_node)
                elif isinstance(node, tn.IfScope):
                    branch_nodes: List[Union[tn.IfScope, tn.ElifScope,
                                             tn.ElseScope]] = [node]
                    j = i + 1
                    while j < n_children and isinstance(
                            scope.children[j], (tn.ElseScope, tn.ElifScope)):
                        branch_nodes.append(scope.children[j])
                        skip_indices.append(j)
                        j += 1

                    conditional = node.cond_block
                    scope_inputs, scope_outputs = self.get_scope_node_inputs_outputs(
                        conditional)

                    scope_node = _CFConditional(conditional.label, scope_inputs,
                                                scope_outputs, [])
                    scope_node.conditional = conditional

                    children = []
                    for nbranch, branch in enumerate(branch_nodes):
                        if isinstance(branch, tn.ElseScope):
                            condition = 'else'
                        else:
                            condition = branch.condition.as_string
                        branch_node = _CFSequence(
                            conditional.branches[nbranch][1].label, {}, {}, [])
                        branch_node.parent = scope_node
                        self.traverse_scope(branch, branch_node)
                        children.append((condition, branch_node))
                    scope_node.branches = children
                elif isinstance(node, tn.MapScope):
                    scope_inputs: Dict[str, Tuple[Memlet, List[str]]] = {}
                    scope_outputs: Dict[str, Tuple[Memlet, List[str]]] = {}
                    df_scope_node = node.node
                    for iedge in node.state.in_edges(df_scope_node):
                        if iedge.data.data is not None:
                            if iedge.data.data in scope_inputs:
                                new_subset = SubsetUnion(
                                    scope_inputs[iedge.data.data][0].subset)
                                new_subset.union(iedge.data.subset)
                                scope_inputs[
                                    iedge.data.data][0].subset = new_subset
                            else:
                                scope_inputs[iedge.data.data] = [iedge.data, []]
                    exit_node = node.state.exit_node(df_scope_node)
                    for oedge in node.state.out_edges(exit_node):
                        if oedge.data.data is not None:
                            if oedge.data.data in scope_outputs:
                                new_subset = SubsetUnion(
                                    scope_outputs[oedge.data.data][0].subset)
                                new_subset.union(oedge.data.subset)
                                scope_outputs[
                                    oedge.data.data][0].subset = new_subset
                            else:
                                scope_outputs[oedge.data.data] = [
                                    oedge.data, []
                                ]

                    if not isinstance(df_scope_node, sdnd.MapEntry):
                        raise NotImplementedError()

                    m_ranges = str(df_scope_node.map.range)
                    scope_node = _CFLoop(df_scope_node.map.label, scope_inputs,
                                         scope_outputs, [], True, '',
                                         ', '.join(df_scope_node.map.params),
                                         None, None, None, m_ranges)
                    self.traverse_scope(node, scope_node)
                else:
                    ...
                scope_node.parent = sequence
                sequence.children.append(scope_node)

        if basic_block_nodes is not None:
            basic_block = self.construct_basic_block(basic_block_nodes)
            basic_block.parent = sequence
            sequence.children.append(basic_block)

    def build_control_flow_tree(self) -> List[_CFBlock]:
        stree = as_schedule_tree(self.sdfg, in_place=True)

        for nsdfg in self.sdfg.all_sdfgs_recursive():
            if nsdfg.parent_nsdfg_node:
                for arr in nsdfg.arrays.keys():
                    if arr in nsdfg.parent_nsdfg_node.in_connectors:
                        outer_edge = list(
                            nsdfg.parent.in_edges_by_connector(
                                nsdfg.parent_nsdfg_node, arr))[0]
                        outer_name = outer_edge.data.data
                        if arr != outer_name:
                            inner_desc = nsdfg.arrays[arr]
                            outer_desc = nsdfg.parent_sdfg.arrays[outer_name]
                            if inner_desc.shape == outer_desc.shape:
                                self.nsdfg_mapping[nsdfg.cfg_id][arr] = (
                                    outer_name, None)
                            else:
                                self.nsdfg_mapping[nsdfg.cfg_id][arr] = (
                                    outer_name, outer_edge.data.subset)
                    elif arr in nsdfg.parent_nsdfg_node.out_connectors:
                        outer_edge = list(
                            nsdfg.parent.out_edges_by_connector(
                                nsdfg.parent_nsdfg_node, arr))[0]
                        outer_name = outer_edge.data.data
                        if arr != outer_name:
                            inner_desc = nsdfg.arrays[arr]
                            outer_desc = nsdfg.parent_sdfg.arrays[outer_name]
                            if inner_desc.shape == outer_desc.shape:
                                self.nsdfg_mapping[nsdfg.cfg_id][arr] = (
                                    outer_name, None)
                            else:
                                self.nsdfg_mapping[nsdfg.cfg_id][arr] = (
                                    outer_name, outer_edge.data.subset)

            self.symbols_and_arrays[nsdfg.cfg_id].update(nsdfg.arrays)
            self.symbols_and_arrays[nsdfg.cfg_id].update(nsdfg.symbols)

        self.cf_tree = _CFSequence('SDFG', {}, {}, [])
        self.traverse_scope(stree, self.cf_tree)
        return self.cf_tree

    def _traverse_scope(self, scope: List[_CFBlock],
                        fun: Callable[[_CFBlock], Any]) -> None:
        for block in scope:
            fun(block)

    def _search_input_dependency(
            self,
            scope: _CFSequence,
            block_idx: int,
            dependency: str,
            dep_subset: Range,
            covered: Optional[Subset] = None) -> List[_CFBlock]:
        deps = []
        covered_subs = SubsetUnion(covered)
        i = block_idx - 1
        while i >= 0:
            block = scope.children[i]
            if dependency in block.outputs:
                omem = block.outputs[dependency][0]
                if self._precise:
                    intersects = subsets.intersects(omem.subset, dep_subset)
                else:
                    intersects = True
                if intersects == True or intersects is None:
                    deps.append(block)
                    # TODO: if region, recurse to find actual source.
                    if self._precise:
                        if isinstance(block, _CFConditional):
                            if dependency in block.conditional.certain_writes:
                                actual_write_subset = block.conditional.certain_writes[
                                    dependency].subset
                                actual_intersects = subsets.intersects(
                                    actual_write_subset, dep_subset)
                                if actual_intersects == True or actual_intersects is None:
                                    covered_subs.union(actual_write_subset)
                                    if covered_subs.covers_precise(dep_subset):
                                        break
                        else:
                            covered_subs.union(omem.subset)
                            if covered_subs.covers_precise(dep_subset):
                                break
            i = i - 1
        else:
            # Not yet fully covered, continue upwards, or from the end if inside a loop.
            search_parent = False
            if isinstance(scope, _CFLoop) and not scope.parallel:
                i = len(scope.children) - 1
                while i >= block_idx:
                    block = scope.children[i]
                    if dependency in block.outputs:
                        omem = block.outputs[dependency][0]
                        if self._precise:
                            intersects = subsets.intersects(
                                omem.subset, dep_subset)
                        else:
                            intersects = True
                        if intersects == True or intersects is None:
                            deps.append(block)
                            # TODO: if region, recurse to find actual source.
                            if self._precise:
                                if isinstance(block, _CFConditional):
                                    if dependency in block.conditional.certain_writes:
                                        actual_write_subset = block.conditional.certain_writes[
                                            dependency].subset
                                        actual_intersects = subsets.intersects(
                                            actual_write_subset, dep_subset)
                                        if actual_intersects == True or actual_intersects is None:
                                            covered_subs.union(
                                                actual_write_subset)
                                            if covered_subs.covers_precise(
                                                    dep_subset):
                                                break
                                else:
                                    covered_subs.union(omem.subset)
                                    if covered_subs.covers_precise(dep_subset):
                                        break
                    i = i - 1
                else:
                    # Dependency not fully covered after loop search, continue with the parent.
                    search_parent = True
            else:
                search_parent = True
            parent = scope.parent
            if parent is not None and search_parent:
                if isinstance(parent, _CFConditional):
                    if parent.parent is not None:
                        par_deps = self._search_input_dependency(
                            parent.parent, parent.parent.children.index(parent),
                            dependency, dep_subset, covered_subs)
                        deps.extend(par_deps)
                else:
                    par_deps = self._search_input_dependency(
                        parent, parent.children.index(scope), dependency,
                        dep_subset, covered_subs)
                    deps.extend(par_deps)
        return deps

    def _find_dependencies_sequence(self, sequence: _CFSequence):
        for i, block in enumerate(sequence.children):
            # Find backwards dependencies.
            deps: Dict[str, List[_CFBlock]] = {}
            for idep in block.inputs.keys():
                idep_memlet = block.inputs[idep][0]
                res = self._search_input_dependency(sequence, i, idep,
                                                    idep_memlet.subset)
                deps[idep] = res
            # Make transitively compute output dependencies.
            for idep in deps.keys():
                for dependency in deps[idep]:
                    dependency.outputs[idep][1].append(block)
                    block.inputs[idep][1].append(dependency)

            if isinstance(block, _CFLoop):
                self._find_dependencies_sequence(block)
                if block.loop is not None:
                    # Make sure to look for own meta dependencies in the body of the loop itself too.
                    self_deps: Dict[str, List[_CFBlock]] = defaultdict(list)
                    for code in block.loop.loop_condition.code:
                        for read_memlet in memlets_in_ast(
                                code, self.symbols_and_arrays[
                                    block.loop.sdfg.cfg_id]):
                            res = self._search_input_dependency(
                                block, -1, read_memlet.data, read_memlet.subset)
                            self_deps[read_memlet.data].extend(res)
                    if block.loop.init_statement is not None:
                        for code in block.loop.init_statement.code:
                            for read_memlet in memlets_in_ast(
                                    code, self.symbols_and_arrays[
                                        block.loop.sdfg.cfg_id]):
                                res = self._search_input_dependency(
                                    block, -1, read_memlet.data,
                                    read_memlet.subset)
                                self_deps[read_memlet.data].extend(res)
                    # Make transitively compute output dependencies.
                    for idep in self_deps.keys():
                        for dependency in self_deps[idep]:
                            dependency.outputs[idep][1].append(block)
                            block.inputs[idep][1].append(dependency)
            elif isinstance(block, _CFConditional):
                for _, branch in block.branches:
                    self._find_dependencies_sequence(branch)

    def find_dependencies(self) -> None:
        self._find_dependencies_sequence(self.cf_tree)

    def serialize_block(self, block: _CFBlock) -> dict:
        serialized_inputs = {}
        for inp, (memlet, deps) in block.inputs.items():
            serialized_inputs[inp] = [memlet.to_json(), [d.guid for d in deps]]
        serialized_outputs = {}
        for oup, (memlet, deps) in block.outputs.items():
            serialized_outputs[oup] = [memlet.to_json(), [d.guid for d in deps]]
        serializeable_block = {
            'parent': None if block.parent is None else block.parent.guid,
            'guid': block.guid,
            'inputs': serialized_inputs,
            'outputs': serialized_outputs,
            'type': block.type,
        }
        if isinstance(block, _CFSequence):
            serializeable_block['children'] = [
                self.serialize_block(blk) for blk in block.children
            ]
            if isinstance(block, _CFLoop):
                serializeable_block['parallel'] = block.parallel
                serializeable_block['cond'] = block.cond
                serializeable_block['itvar'] = block.itvar
                serializeable_block['init'] = block.init
                serializeable_block['update'] = block.update
                serializeable_block['nexec'] = block.nexec
                serializeable_block['ranges'] = block.ranges
        if isinstance(block, _CFConditional):
            serializeable_block['branches'] = [(c, self.serialize_block(branch))
                                               for c, branch in block.branches]
        return serializeable_block

    def save_overview(self, path: str) -> None:
        serialized = self.serialize_block(self.cf_tree)
        with open(path, 'w') as fp:
            json.dump(serialized, fp, indent=2)
