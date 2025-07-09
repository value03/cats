# Copyright (c) 2025, Scalable Parallel Computing Lab (SPCL), ETH Zurich, and
# the C.A.T.S. authors. All rights reserved.
from dace.codegen.prettycode import CodeIOStream
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import scope_contains_scope
from dace.sdfg.state import ControlFlowRegion, SDFGState, StateSubgraphView
import functools
import itertools

from dace import data, dtypes, registry, memlet as mmlt, subsets, Config
from dace.sdfg.utils import dynamic_map_inputs
from dace.codegen import cppunparse
from dace.codegen.common import sym2cpp
from dace.frontend import operations
from dace.sdfg import nodes
from dace.sdfg import (ScopeSubgraphView, SDFG, is_array_stream_view,
                       NodeNotExpandedError)
from dace.sdfg.validation import validate_memlet_data
from typing import TYPE_CHECKING, Optional, Tuple, Union

from dace.codegen.targets import cpp
from dace.codegen.targets.target import TargetCodeGenerator, make_absolute
from dace.codegen.dispatcher import DefinedType

if TYPE_CHECKING:
    from cats_dace.cats_trace_extractor import CATSTraceExtractor
    from dace.codegen.dispatcher import TargetDispatcher


@registry.autoregister_params(name='cpu')
class CPUCodeGen(TargetCodeGenerator):
    """ SDFG CPU code generator. """

    title = "CPU"
    target_name = "cpu"
    language = "cpp"

    def _define_sdfg_arguments(self, sdfg, arglist):

        # NOTE: Multi-nesting with container arrays must be further investigated.
        def _visit_structure(struct: data.Structure,
                             args: dict,
                             prefix: str = ''):
            for k, v in struct.members.items():
                if isinstance(v, data.Structure):
                    _visit_structure(v, args, f'{prefix}->{k}')
                elif isinstance(v, data.ContainerArray):
                    _visit_structure(v.stype, args, f'{prefix}->{k}')
                if isinstance(v, data.Data):
                    args[f'{prefix}->{k}'] = v

        # Keeps track of generated connectors, so we know how to access them in nested scopes
        args = dict(arglist)
        for name, arg_type in arglist.items():
            if isinstance(arg_type, data.Structure):
                desc = sdfg.arrays[name]
                _visit_structure(arg_type, args, name)
            elif isinstance(arg_type, data.ContainerArray):
                desc = sdfg.arrays[name]
                desc = desc.stype
                if isinstance(desc, data.Structure):
                    _visit_structure(desc, args, name)

        for name, arg_type in args.items():
            if isinstance(arg_type, data.Scalar):
                # GPU global memory is only accessed via pointers
                # TODO(later): Fix workaround somehow
                if arg_type.storage is dtypes.StorageType.GPU_Global:
                    self._dispatcher.defined_vars.add(
                        name, DefinedType.Pointer,
                        dtypes.pointer(arg_type.dtype).ctype)
                    continue

                self._dispatcher.defined_vars.add(name, DefinedType.Scalar,
                                                  arg_type.dtype.ctype)
            elif isinstance(arg_type, data.Array):
                self._dispatcher.defined_vars.add(
                    name, DefinedType.Pointer,
                    dtypes.pointer(arg_type.dtype).ctype)
            elif isinstance(arg_type, data.Stream):
                if arg_type.is_stream_array():
                    self._dispatcher.defined_vars.add(name,
                                                      DefinedType.StreamArray,
                                                      arg_type.as_arg(name=''))
                else:
                    self._dispatcher.defined_vars.add(name, DefinedType.Stream,
                                                      arg_type.as_arg(name=''))
            elif isinstance(arg_type, data.Structure):
                self._dispatcher.defined_vars.add(name, DefinedType.Pointer,
                                                  arg_type.dtype.ctype)
            else:
                raise TypeError(
                    "Unrecognized argument type: {t} (value {v})".format(
                        t=type(arg_type).__name__, v=str(arg_type)))

    def __init__(self, frame_codegen: 'CATSTraceExtractor', sdfg: SDFG):
        self._frame = frame_codegen
        self._dispatcher: 'TargetDispatcher' = frame_codegen.dispatcher
        self.calling_codegen = self
        dispatcher = self._dispatcher

        self._locals = cppunparse.CPPLocals()
        # Scope depth (for defining locals)
        self._ldepth = 0

        # Keep nested SDFG schedule when descending into it
        self._toplevel_schedule = None

        # FIXME: this allows other code generators to change the CPU
        # behavior to assume that arrays point to packed types, thus dividing
        # all addresess by the vector length.
        self._packed_types = False

        # Keep track of traversed nodes
        self._generated_nodes = set()

        # Keep track of generated NestedSDG, and the name of the assigned function
        self._generated_nested_sdfg = dict()

        # Keeps track of generated connectors, so we know how to access them in nested scopes
        arglist = dict(self._frame.arglist)
        self._define_sdfg_arguments(sdfg, arglist)

        # Register dispatchers
        dispatcher.register_node_dispatcher(self)
        dispatcher.register_map_dispatcher([
            dtypes.ScheduleType.CPU_Multicore,
            dtypes.ScheduleType.CPU_Persistent, dtypes.ScheduleType.Sequential
        ], self)

        cpu_storage = [
            dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_ThreadLocal,
            dtypes.StorageType.Register
        ]
        dispatcher.register_array_dispatcher(cpu_storage, self)

        # Register CPU copies (all internal pairs)
        for src_storage, dst_storage in itertools.product(
                cpu_storage, cpu_storage):
            dispatcher.register_copy_dispatcher(src_storage, dst_storage, None,
                                                self)

    @staticmethod
    def cmake_options():
        options = []

        if Config.get('compiler', 'cpu', 'executable'):
            compiler = make_absolute(Config.get('compiler', 'cpu',
                                                'executable'))
            options.append('-DCMAKE_CXX_COMPILER="{}"'.format(compiler))

        if Config.get('compiler', 'cpu', 'args'):
            flags = Config.get('compiler', 'cpu', 'args')
            options.append('-DCMAKE_CXX_FLAGS="{}"'.format(flags))

        return options

    def get_generated_codeobjects(self):
        # CPU target generates inline code
        return []

    @property
    def has_initializer(self):
        return False

    @property
    def has_finalizer(self):
        return False

    def generate_scope(self, sdfg: SDFG, cfg: ControlFlowRegion,
                       dfg_scope: ScopeSubgraphView, state_id: int,
                       function_stream: CodeIOStream,
                       callsite_stream: CodeIOStream) -> None:
        entry_node = dfg_scope.source_nodes()[0]
        self.generate_node(sdfg, cfg, dfg_scope, state_id, entry_node,
                           function_stream, callsite_stream)
        self._dispatcher.dispatch_subgraph(sdfg,
                                           cfg,
                                           dfg_scope,
                                           state_id,
                                           function_stream,
                                           callsite_stream,
                                           skip_entry_node=True)

    def generate_node(self, sdfg: SDFG, cfg: ControlFlowRegion,
                      dfg: ScopeSubgraphView, state_id: int, node: nodes.Node,
                      function_stream: CodeIOStream,
                      callsite_stream: CodeIOStream) -> None:
        # Dynamically obtain node generator according to class name
        try:
            gen = getattr(self, "_generate_" + type(node).__name__)
        except AttributeError:
            if isinstance(node, nodes.LibraryNode):
                raise NodeNotExpandedError(sdfg, state_id, dfg.node_id(node))
            raise

        gen(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

        # Mark node as "generated"
        self._generated_nodes.add(node)
        self._locals.clear_scope(self._ldepth + 1)

    def copy_memory(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        src_node: Union[nodes.Tasklet, nodes.AccessNode],
        dst_node: Union[nodes.Tasklet, nodes.AccessNode],
        edge: Tuple[nodes.Node, Optional[str], nodes.Node, Optional[str],
                    mmlt.Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if isinstance(src_node, nodes.Tasklet):
            src_storage = dtypes.StorageType.Register
            try:
                src_parent = dfg.entry_node(src_node)
            except KeyError:
                src_parent = None
            dst_schedule = None if src_parent is None else src_parent.map.schedule
        else:
            src_storage = src_node.desc(sdfg).storage

        if isinstance(dst_node, nodes.Tasklet):
            dst_storage = dtypes.StorageType.Register
        else:
            dst_storage = dst_node.desc(sdfg).storage

        try:
            dst_parent = dfg.entry_node(dst_node)
        except KeyError:
            dst_parent = None
        dst_schedule = None if dst_parent is None else dst_parent.map.schedule

        state_dfg = cfg.node(state_id)

        # Emit actual copy
        self._emit_copy(
            sdfg,
            cfg,
            state_id,
            src_node,
            src_storage,
            dst_node,
            dst_storage,
            dst_schedule,
            edge,
            state_dfg,
            callsite_stream,
        )

    def _emit_copy(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        src_node: nodes.Node,
        src_storage: dtypes.StorageType,
        dst_node: nodes.Node,
        dst_storage: dtypes.StorageType,
        dst_schedule: dtypes.ScheduleType,
        edge: Tuple[nodes.Node, Optional[str], nodes.Node, Optional[str],
                    mmlt.Memlet],
        dfg: StateSubgraphView,
        stream: CodeIOStream,
    ) -> None:
        u, uconn, v, vconn, memlet = edge
        orig_vconn = vconn

        # Determine memlet directionality
        anode = None
        if isinstance(src_node, nodes.AccessNode) and validate_memlet_data(
                memlet.data, src_node.data):
            write = True
            anode = src_node
        elif isinstance(dst_node, nodes.AccessNode) and validate_memlet_data(
                memlet.data, dst_node.data):
            write = False
            anode = dst_node
        elif isinstance(src_node, nodes.CodeNode) and isinstance(
                dst_node, nodes.CodeNode):
            # Code->Code copy (not read nor write)
            raise RuntimeError(
                "Copying between code nodes is only supported as part of the participating nodes"
            )
        elif uconn is None and vconn is None and memlet.data is None and dst_schedule == dtypes.ScheduleType.Sequential:
            # Sequential dependency edge
            return
        else:
            raise LookupError("Memlet does not point to any of the nodes")

        if isinstance(dst_node, nodes.Tasklet):
            # Copy into tasklet
            self.memlet_definition(sdfg,
                                   memlet,
                                   False,
                                   vconn,
                                   dst_node.in_connectors[vconn],
                                   anode=anode)
            return
        elif isinstance(src_node, nodes.Tasklet):
            # Copy out of tasklet
            self.memlet_definition(sdfg,
                                   memlet,
                                   True,
                                   uconn,
                                   src_node.out_connectors[uconn],
                                   anode=anode)
            return
        else:  # Copy array-to-array
            src_nodedesc = src_node.desc(sdfg)
            dst_nodedesc = dst_node.desc(sdfg)

            if write:
                vconn = cpp.ptr(dst_node.data, dst_nodedesc, sdfg, self._frame)
            ctype = dst_nodedesc.dtype.ctype

            #############################################
            # Corner cases

            # Setting a reference
            if isinstance(dst_nodedesc, data.Reference) and orig_vconn == 'set':
                srcptr = cpp.ptr(src_node.data, src_nodedesc, sdfg, self._frame)
                defined_type, _ = self._dispatcher.defined_vars.get(srcptr)
                #stream.write(
                #    "%s = %s;" % (vconn, cpp.cpp_ptr_expr(sdfg, memlet, defined_type)),
                #    cfg,
                #    state_id,
                #    [src_node, dst_node],
                #)
                return

            # Writing from/to a stream
            if isinstance(
                    sdfg.arrays[memlet.data],
                    data.Stream) or (isinstance(src_node, nodes.AccessNode)
                                     and isinstance(src_nodedesc, data.Stream)):
                # Identify whether a stream is writing to an array
                if isinstance(dst_nodedesc,
                              (data.Scalar, data.Array)) and isinstance(
                                  src_nodedesc, data.Stream):
                    # Stream -> Array - pop bulk
                    if is_array_stream_view(sdfg, dfg, src_node):
                        return  # Do nothing (handled by ArrayStreamView)

                    array_subset = (memlet.subset if memlet.data
                                    == dst_node.data else memlet.other_subset)
                    if array_subset is None:  # Need to use entire array
                        array_subset = subsets.Range.from_array(dst_nodedesc)

                    # stream_subset = (memlet.subset
                    #                  if memlet.data == src_node.data else
                    #                  memlet.other_subset)
                    stream_subset = memlet.subset
                    if memlet.data != src_node.data and memlet.other_subset:
                        stream_subset = memlet.other_subset

                    stream_expr = cpp.cpp_offset_expr(src_nodedesc,
                                                      stream_subset)
                    array_expr = cpp.cpp_offset_expr(dst_nodedesc, array_subset)
                    assert functools.reduce(lambda a, b: a * b,
                                            src_nodedesc.shape, 1) == 1
                    #stream.write(
                    #    "{s}.pop(&{arr}[{aexpr}], {maxsize});".format(s=cpp.ptr(src_node.data, src_nodedesc, sdfg,
                    #                                                            self._frame),
                    #                                                  arr=cpp.ptr(dst_node.data, dst_nodedesc, sdfg,
                    #                                                              self._frame),
                    #                                                  aexpr=array_expr,
                    #                                                  maxsize=cpp.sym2cpp(array_subset.num_elements())),
                    #    cfg,
                    #    state_id,
                    #    [src_node, dst_node],
                    #)
                    return
                # Array -> Stream - push bulk
                if isinstance(src_nodedesc,
                              (data.Scalar, data.Array)) and isinstance(
                                  dst_nodedesc, data.Stream):
                    #if isinstance(src_nodedesc, data.Scalar):
                    #    #stream.write(
                    #    #    "{s}.push({arr});".format(s=cpp.ptr(dst_node.data, dst_nodedesc, sdfg, self._frame),
                    #    #                              arr=cpp.ptr(src_node.data, src_nodedesc, sdfg, self._frame)),
                    #    #    cfg,
                    #    #    state_id,
                    #    #    [src_node, dst_node],
                    #    #)
                    #elif hasattr(src_nodedesc, "src"):  # ArrayStreamView
                    #    stream.write(
                    #        "{s}.push({arr});".format(s=cpp.ptr(dst_node.data, dst_nodedesc, sdfg, self._frame),
                    #                                  arr=cpp.ptr(src_nodedesc.src, sdfg.arrays[src_nodedesc.src], sdfg,
                    #                                              self._frame)),
                    #        cfg,
                    #        state_id,
                    #        [src_node, dst_node],
                    #    )
                    #else:
                    #    copysize = " * ".join([cpp.sym2cpp(s) for s in memlet.subset.size()])
                    #    stream.write(
                    #        "{s}.push({arr}, {size});".format(s=cpp.ptr(dst_node.data, dst_nodedesc, sdfg, self._frame),
                    #                                          arr=cpp.ptr(src_node.data, src_nodedesc, sdfg,
                    #                                                      self._frame),
                    #                                          size=copysize),
                    #        cfg,
                    #        state_id,
                    #        [src_node, dst_node],
                    #    )
                    return
                else:
                    # Unknown case
                    raise NotImplementedError

            #############################################

            state_dfg: SDFGState = cfg.nodes()[state_id]

            read_subset = memlet.subset if write else memlet.other_subset
            write_subset = memlet.other_subset if write else memlet.subset
            self._frame.register_access(src_node.data, sdfg, 'read',
                                        read_subset, state_dfg, src_node, edge)
            self._frame.register_access(dst_node.data, sdfg, 'write',
                                        write_subset, state_dfg, dst_node, edge)

    ###########################################################################
    # Memlet handling

    def write_and_resolve_expr(self,
                               sdfg: SDFG,
                               memlet: mmlt.Memlet,
                               nc: bool,
                               outname: str,
                               inname: str,
                               indices=None,
                               dtype=None):
        """
        Emits a conflict resolution call from a memlet.
        """

        redtype = operations.detect_reduction_type(memlet.wcr)
        atomic = "_atomic" if not nc else ""
        ptrname = cpp.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg,
                          self._frame)
        defined_type, _ = self._dispatcher.defined_vars.get(ptrname)
        if isinstance(indices, str):
            ptr = '%s + %s' % (cpp.cpp_ptr_expr(
                sdfg, memlet, defined_type, codegen=self._frame), indices)
        else:
            ptr = cpp.cpp_ptr_expr(sdfg,
                                   memlet,
                                   defined_type,
                                   indices=indices,
                                   codegen=self._frame)

        if isinstance(dtype, dtypes.pointer):
            dtype = dtype.base_type

        # If there is a type mismatch and more than one element is used, cast
        # pointer (vector->vector WCR). Otherwise, generate vector->scalar
        # (horizontal) reduction.
        vec_prefix = ''
        vec_suffix = ''
        dst_dtype = sdfg.arrays[memlet.data].dtype
        if (isinstance(dtype, dtypes.vector)
                and not isinstance(dst_dtype, dtypes.vector)):
            if memlet.subset.num_elements() != 1:
                ptr = f'({dtype.ctype} *)({ptr})'
            else:
                vec_prefix = 'v'
                vec_suffix = f'<{dtype.veclen}>'
                dtype = dtype.base_type

        func = f'{vec_prefix}reduce{atomic}{vec_suffix}'

        # Special call for detected reduction types
        if redtype != dtypes.ReductionType.Custom:
            credtype = "dace::ReductionType::" + str(
                redtype)[str(redtype).find(".") + 1:]
            return (
                f'dace::wcr_fixed<{credtype}, {dtype.ctype}>::{func}({ptr}, {inname})'
            )

        # General reduction
        custom_reduction = cpp.unparse_cr(sdfg, memlet.wcr, dtype)
        return (
            f'dace::wcr_custom<{dtype.ctype}>:: template {func}({custom_reduction}, {ptr}, {inname})'
        )

    def process_out_memlets(self,
                            sdfg: SDFG,
                            cfg: ControlFlowRegion,
                            state_id: int,
                            node: nodes.Node,
                            dfg: StateSubgraphView,
                            dispatcher: 'TargetDispatcher',
                            result: CodeIOStream,
                            locals_defined: bool,
                            function_stream: CodeIOStream,
                            skip_wcr: bool = False,
                            codegen: Optional[TargetCodeGenerator] = None):
        codegen = codegen if codegen is not None else self
        state: SDFGState = cfg.nodes()[state_id]
        scope_dict = state.scope_dict()

        for edge in dfg.out_edges(node):
            _, uconn, v, _, memlet = edge
            if skip_wcr and memlet.wcr is not None:
                continue
            dst_edge = dfg.memlet_path(edge)[-1]
            dst_node = dst_edge.dst

            # Target is neither a data nor a tasklet node
            if isinstance(node, nodes.AccessNode) and (
                    not isinstance(dst_node, nodes.AccessNode)
                    and not isinstance(dst_node, nodes.CodeNode)):
                continue

            # Skip array->code (will be handled as a tasklet input)
            if isinstance(node, nodes.AccessNode) and isinstance(
                    v, nodes.CodeNode):
                continue

            # code->code (e.g., tasklet to tasklet)
            if isinstance(dst_node, nodes.CodeNode) and edge.src_conn:
                continue

            # If the memlet is not pointing to a data node (e.g. tasklet), then
            # the tasklet will take care of the copy
            if not isinstance(dst_node, nodes.AccessNode):
                continue
            # If the memlet is pointing into an array in an inner scope, then
            # the inner scope (i.e., the output array) must handle it
            if scope_dict[node] != scope_dict[dst_node] and scope_contains_scope(
                    scope_dict, node, dst_node):
                continue

            # Array to tasklet (path longer than 1, handled at tasklet entry)
            if node == dst_node:
                continue

            # Tasklet -> array
            if isinstance(node, nodes.CodeNode):
                if not uconn:
                    raise SyntaxError(
                        "Cannot copy memlet without a local connector: {} to {}"
                        .format(str(edge.src), str(edge.dst)))

                conntype = node.out_connectors[uconn]
                is_scalar = not isinstance(conntype, dtypes.pointer)
                if isinstance(conntype, dtypes.pointer) and sdfg.arrays[
                        memlet.data].dtype == conntype:
                    is_scalar = True  # Pointer to pointer assignment
                is_stream = isinstance(sdfg.arrays[memlet.data], data.Stream)
                is_refset = isinstance(
                    sdfg.arrays[memlet.data],
                    data.Reference) and dst_edge.dst_conn == 'set'

                if (is_scalar and not memlet.dynamic
                        and not is_stream) or is_refset:
                    out_local_name = "    __" + uconn
                    in_local_name = uconn
                    if not locals_defined:
                        out_local_name = self.memlet_ctor(
                            sdfg, memlet, node.out_connectors[uconn], True)
                        in_memlets = [d for _, _, _, _, d in dfg.in_edges(node)]
                        assert len(in_memlets) == 1
                        in_local_name = self.memlet_ctor(
                            sdfg, in_memlets[0], node.out_connectors[uconn],
                            False)

                    if memlet.wcr is not None:
                        self.memlet_definition(sdfg,
                                               memlet,
                                               False,
                                               out_local_name,
                                               conntype,
                                               anode=dst_node)
                        self.memlet_definition(sdfg,
                                               memlet,
                                               True,
                                               out_local_name,
                                               conntype,
                                               anode=dst_node)
                    else:
                        if isinstance(node, nodes.NestedSDFG):
                            # This case happens with nested SDFG outputs,
                            # which we skip since the memlets are references
                            continue
                        self.memlet_definition(sdfg,
                                               memlet,
                                               True,
                                               out_local_name,
                                               conntype,
                                               anode=dst_node)

            # Dispatch array-to-array outgoing copies here
            elif isinstance(node, nodes.AccessNode):
                if dst_node != node and not isinstance(dst_node, nodes.Tasklet):
                    dispatcher.dispatch_copy(node, dst_node, edge, sdfg, cfg,
                                             dfg, state_id, function_stream,
                                             result)

    def make_ptr_assignment(self,
                            src_expr,
                            src_dtype,
                            dst_expr,
                            dst_dtype,
                            codegen=None):
        """
        Write source to destination, where the source is a scalar, and the
        destination is a pointer.

        :return: String of C++ performing the write.
        """
        codegen = codegen or self
        # If there is a type mismatch, cast pointer
        dst_expr = codegen.make_ptr_vector_cast(dst_expr, dst_dtype, src_dtype,
                                                True, DefinedType.Pointer)
        return f"{dst_expr} = {src_expr};"

    def memlet_view_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet, dtype,
                         is_output: bool) -> str:
        memlet_params = []

        memlet_name = cpp.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg,
                              self._frame)
        def_type, _ = self._dispatcher.defined_vars.get(memlet_name)

        if def_type == DefinedType.Pointer:
            memlet_expr = memlet_name  # Common case
        elif def_type == DefinedType.Scalar:
            memlet_expr = "&" + memlet_name
        else:
            raise TypeError("Unsupported connector type {}".format(def_type))

        if isinstance(memlet.subset, subsets.Indices):

            # FIXME: _packed_types influences how this offset is
            # generated from the FPGA codegen. We should find a nicer solution.
            if self._packed_types is True:
                offset = cpp.cpp_array_expr(sdfg,
                                            memlet,
                                            False,
                                            codegen=self._frame)
            else:
                offset = cpp.cpp_array_expr(sdfg,
                                            memlet,
                                            False,
                                            codegen=self._frame)

            # Compute address
            memlet_params.append(memlet_expr + " + " + offset)
            dims = 0

        else:

            if isinstance(memlet.subset, subsets.Range):

                dims = len(memlet.subset.ranges)

                # FIXME: _packed_types influences how this offset is
                # generated from the FPGA codegen. We should find a nicer
                # solution.
                if self._packed_types is True:
                    offset = cpp.cpp_offset_expr(sdfg.arrays[memlet.data],
                                                 memlet.subset)
                else:
                    offset = cpp.cpp_offset_expr(sdfg.arrays[memlet.data],
                                                 memlet.subset)
                if offset == "0":
                    memlet_params.append(memlet_expr)
                else:
                    if def_type != DefinedType.Pointer:
                        raise RuntimeError(
                            "Cannot offset address of connector {} of type {}".
                            format(memlet_name, def_type))
                    memlet_params.append(memlet_expr + " + " + offset)

                # Dimensions to remove from view (due to having one value)
                indexdims = []
                strides = sdfg.arrays[memlet.data].strides

                # Figure out dimensions for scalar version
                dimlen = dtype.veclen if isinstance(dtype, dtypes.vector) else 1
                for dim, (rb, re, rs) in enumerate(memlet.subset.ranges):
                    try:
                        # Check for number of elements in contiguous dimension
                        # (with respect to vector length)
                        if strides[dim] == 1 and (re - rb) == dimlen - 1:
                            indexdims.append(dim)
                        elif (re - rb) == 0:  # Elements in other dimensions
                            indexdims.append(dim)
                    except TypeError:
                        # Cannot determine truth value of Relational
                        pass

                # Remove index (one scalar) dimensions
                dims -= len(indexdims)

                if dims > 0:
                    strides = memlet.subset.absolute_strides(strides)
                    # Filter out index dims
                    strides = [
                        s for i, s in enumerate(strides) if i not in indexdims
                    ]
                    # Use vector length to adapt strides
                    for i in range(len(strides) - 1):
                        strides[i] /= dimlen
                    memlet_params.extend(sym2cpp(strides))
                    dims = memlet.subset.data_dims()

            else:
                raise RuntimeError('Memlet type "%s" not implemented' %
                                   memlet.subset)

        # If there is a type mismatch, cast pointer (used in vector
        # packing/unpacking)
        if dtype != sdfg.arrays[memlet.data].dtype:
            memlet_params[0] = '(%s *)(%s)' % (dtype.ctype, memlet_params[0])

        return "dace::ArrayView%s<%s, %d, 1, 1> (%s)" % (
            "Out" if is_output else "In",
            dtype.ctype,
            dims,
            ", ".join(memlet_params),
        )

    def memlet_definition(self,
                          sdfg: SDFG,
                          memlet: mmlt.Memlet,
                          output: bool,
                          local_name: str,
                          conntype: Union[data.Data, dtypes.typeclass] = None,
                          allow_shadowing: bool = False,
                          codegen: 'CPUCodeGen' = None,
                          anode: Optional[nodes.AccessNode] = None):
        rw_mode = 'read' if not output else 'write'
        self._frame.register_access(memlet.data, sdfg, rw_mode, memlet.subset,
                                    memlet._state, anode, memlet._edge)
        return ''

    def memlet_stream_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet) -> str:
        stream = sdfg.arrays[memlet.data]
        return memlet.data + ("[{}]".format(
            cpp.cpp_offset_expr(stream, memlet.subset)) if isinstance(
                stream, data.Stream) and stream.is_stream_array() else "")

    def memlet_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet, dtype,
                    is_output: bool) -> str:
        ptrname = cpp.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg,
                          self._frame)
        def_type, _ = self._dispatcher.defined_vars.get(ptrname)

        if def_type in [
                DefinedType.Stream, DefinedType.Object, DefinedType.StreamArray
        ]:
            return self.memlet_stream_ctor(sdfg, memlet)

        elif def_type in [DefinedType.Pointer, DefinedType.Scalar]:
            return self.memlet_view_ctor(sdfg, memlet, dtype, is_output)

        else:
            raise NotImplementedError(
                "Connector type {} not yet implemented".format(def_type))

    #########################################################################
    # Dynamically-called node dispatchers

    def _generate_Tasklet(self,
                          sdfg: SDFG,
                          cfg: ControlFlowRegion,
                          dfg: StateSubgraphView,
                          state_id: int,
                          node: nodes.Tasklet,
                          function_stream: CodeIOStream,
                          callsite_stream: CodeIOStream,
                          codegen=None):
        # Allow other code generators to call this with a callback
        codegen = codegen or self
        state_dfg: SDFGState = cfg.nodes()[state_id]

        inner_stream = CodeIOStream()

        # Prepare preamble and code for after memlets
        after_memlets_stream = CodeIOStream()
        codegen.generate_tasklet_preamble(sdfg, cfg, dfg, state_id, node,
                                          function_stream, callsite_stream,
                                          after_memlets_stream)

        self._dispatcher.defined_vars.enter_scope(node)

        arrays = set()
        for edge in state_dfg.in_edges(node):
            u = edge.src
            memlet = edge.data
            src_node = state_dfg.memlet_path(edge)[0].src

            if edge.dst_conn:  # Not (None or "")
                if edge.dst_conn in arrays:  # Disallow duplicates
                    raise SyntaxError("Duplicates found in memlets")
                ctype = node.in_connectors[edge.dst_conn].ctype
                # Special case: code->code
                if isinstance(src_node, nodes.CodeNode):
                    shared_data_name = edge.data.data
                    if not shared_data_name:
                        # Very unique name. TODO: Make more intuitive
                        shared_data_name = '__dace_%d_%d_%d_%d_%s' % (
                            cfg.cfg_id, state_id, dfg.node_id(src_node),
                            dfg.node_id(node), edge.src_conn)

                    # Read variable from shared storage
                    defined_type, _ = self._dispatcher.defined_vars.get(
                        shared_data_name)
                    if defined_type in (DefinedType.Scalar,
                                        DefinedType.Pointer):
                        assign_str = (
                            f"const {ctype} {edge.dst_conn} = {shared_data_name};"
                        )
                    else:
                        assign_str = (
                            f"const {ctype} &{edge.dst_conn} = {shared_data_name};"
                        )
                    #inner_stream.write(assign_str, cfg, state_id, [edge.src, edge.dst])
                    self._dispatcher.defined_vars.add(edge.dst_conn,
                                                      defined_type,
                                                      f"const {ctype}")

                else:
                    self._dispatcher.dispatch_copy(src_node, node, edge, sdfg,
                                                   cfg, dfg, state_id,
                                                   function_stream,
                                                   inner_stream)

                # Also define variables in the C++ unparser scope
                self._locals.define(edge.dst_conn, -1, self._ldepth + 1, ctype)
                arrays.add(edge.dst_conn)

        # Use outgoing edges to preallocate output local vars
        # in two stages: first we preallocate for data<->code cases,
        # followed by code<->code
        tasklet_out_connectors = set()
        for edge in state_dfg.out_edges(node):
            dst_node = state_dfg.memlet_path(edge)[-1].dst
            if isinstance(dst_node, nodes.CodeNode):
                # Handling this in a separate pass just below
                continue

            if edge.src_conn:
                if edge.src_conn in tasklet_out_connectors:  # Disallow duplicates
                    continue

                self._dispatcher.dispatch_output_definition(
                    node, dst_node, edge, sdfg, cfg, dfg, state_id,
                    function_stream, inner_stream)

                # Also define variables in the C++ unparser scope
                self._locals.define(edge.src_conn, -1, self._ldepth + 1,
                                    node.out_connectors[edge.src_conn].ctype)
                tasklet_out_connectors.add(edge.src_conn)

        # Generate pre-memlet tasklet postamble
        codegen.generate_tasklet_postamble(sdfg, cfg, dfg, state_id, node,
                                           function_stream, inner_stream,
                                           after_memlets_stream)

        # Process outgoing memlets
        codegen.process_out_memlets(sdfg, cfg, state_id, node, dfg,
                                    self._dispatcher, inner_stream, True,
                                    function_stream)

        self._locals.clear_scope(self._ldepth + 1)
        self._dispatcher.defined_vars.exit_scope(node)

    def define_out_memlet(self, sdfg: SDFG, cfg: ControlFlowRegion,
                          state_dfg: StateSubgraphView, state_id: int,
                          src_node: nodes.Node, dst_node: nodes.Node,
                          edge: MultiConnectorEdge[mmlt.Memlet],
                          function_stream: CodeIOStream,
                          callsite_stream: CodeIOStream) -> None:
        cdtype = src_node.out_connectors[edge.src_conn]
        if isinstance(sdfg.arrays[edge.data.data], data.Stream):
            pass
        elif isinstance(cdtype,
                        dtypes.pointer):  # If pointer, also point to output
            desc = sdfg.arrays[edge.data.data]

            # If reference set, do not emit initial assignment
            is_refset = isinstance(desc,
                                   data.Reference) and state_dfg.memlet_path(
                                       edge)[-1].dst_conn == 'set'

            if not is_refset and not isinstance(desc.dtype, dtypes.pointer):
                anode = None if not isinstance(dst_node,
                                               nodes.AccessNode) else dst_node
                self.memlet_definition(sdfg,
                                       edge.data,
                                       True,
                                       edge.data.data,
                                       anode=anode)
            else:
                pass
        else:
            pass

    def _generate_NestedSDFG(self, sdfg: SDFG, cfg: ControlFlowRegion,
                             dfg: ScopeSubgraphView, state_id: int,
                             node: nodes.NestedSDFG,
                             function_stream: CodeIOStream,
                             callsite_stream: CodeIOStream):
        sdfg_label = "%s_%d_%d_%d" % (node.sdfg.name, cfg.cfg_id, state_id,
                                      dfg.node_id(node))
        self._frame.generate_timeline(node.sdfg, node.schedule, sdfg_label)

    def _generate_MapEntry(self, sdfg: SDFG, cfg: ControlFlowRegion,
                           dfg: StateSubgraphView, state_id: int,
                           node: nodes.MapEntry, function_stream: CodeIOStream,
                           callsite_stream: CodeIOStream):
        inner_stream = CodeIOStream()
        state_dfg = cfg.state(state_id)
        # Define all input connectors of this map entry
        for e in dynamic_map_inputs(state_dfg, node):
            if cpp.ptr(e.data.data, sdfg.arrays[e.data.data], sdfg,
                       self._frame) != e.dst_conn:
                self.memlet_definition(sdfg, e.data, False, e.dst_conn,
                                       e.dst.in_connectors[e.dst_conn])

        self.generate_scope_preamble(sdfg, dfg, state_id, function_stream,
                                     callsite_stream, inner_stream)

        # Emit nested loops
        for i, r in enumerate(node.map.range):
            var = node.map.params[i]
            begin, end, skip = r
            ...

        self._frame.allocate_arrays_in_scope(cfg, node, state_id)

    def _generate_MapExit(self, sdfg: SDFG, cfg: ControlFlowRegion,
                          dfg: StateSubgraphView, state_id: int,
                          node: nodes.MapExit, function_stream: CodeIOStream,
                          callsite_stream: CodeIOStream) -> None:
        scope_dict = dfg.scope_dict()
        map_node = scope_dict[node]
        # Emit internal transient array deallocation
        self._frame.deallocate_arrays_in_scope(cfg, map_node)

    def _generate_ConsumeEntry(self, sdfg: SDFG, cfg: ControlFlowRegion,
                               dfg: StateSubgraphView, state_id: int,
                               node: nodes.ConsumeEntry,
                               function_stream: CodeIOStream,
                               callsite_stream: CodeIOStream) -> None:
        # Emit internal transient array allocation
        self._frame.allocate_arrays_in_scope(cfg, node, state_id)

    def _generate_ConsumeExit(self, sdfg: SDFG, cfg: ControlFlowRegion,
                              dfg: StateSubgraphView, state_id: int,
                              node: nodes.ConsumeExit,
                              function_stream: CodeIOStream,
                              callsite_stream: CodeIOStream) -> None:
        scope_dict = dfg.scope_dict()
        entry_node = scope_dict[node]
        # Emit internal transient array deallocation
        self._frame.deallocate_arrays_in_scope(cfg, entry_node)

    def _generate_AccessNode(self, sdfg: SDFG, cfg: ControlFlowRegion,
                             dfg: StateSubgraphView, state_id: int,
                             node: nodes.Node, function_stream: CodeIOStream,
                             callsite_stream: CodeIOStream) -> None:
        state_dfg: SDFGState = cfg.nodes()[state_id]

        sdict = state_dfg.scope_dict()
        for edge in state_dfg.in_edges(node):
            predecessor, _, _, _, memlet = edge
            if memlet.data is None:
                continue  # If the edge has to be skipped

            # Determines if this path ends here or has a definite source (array) node
            memlet_path = state_dfg.memlet_path(edge)
            if memlet_path[-1].dst == node:
                src_node = memlet_path[0].src
                # Only generate code in case this is the innermost scope
                # (copies are generated at the inner scope, where both arrays exist)
                if (scope_contains_scope(sdict, src_node, node)
                        and sdict[src_node] != sdict[node]):
                    self._dispatcher.dispatch_copy(src_node, node, edge, sdfg,
                                                   cfg, dfg, state_id,
                                                   function_stream,
                                                   callsite_stream)

        # Process outgoing memlets (array-to-array write should be emitted
        # from the first leading edge out of the array)
        self.process_out_memlets(sdfg, cfg, state_id, node, dfg,
                                 self._dispatcher, callsite_stream, False,
                                 function_stream)

    # Methods for subclasses to override

    def generate_scope_preamble(self, sdfg, dfg_scope, state_id,
                                function_stream, outer_stream, inner_stream):
        """
        Generates code for the beginning of an SDFG scope, outputting it to
        the given code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param outer_stream: A `CodeIOStream` object that points
                             to the code before the scope generation (e.g.,
                             before for-loops or kernel invocations).
        :param inner_stream: A `CodeIOStream` object that points
                             to the beginning of the scope code (e.g.,
                             inside for-loops or beginning of kernel).
        """
        pass

    def generate_scope_postamble(self, sdfg, dfg_scope, state_id,
                                 function_stream, outer_stream, inner_stream):
        """
        Generates code for the end of an SDFG scope, outputting it to
        the given code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param outer_stream: A `CodeIOStream` object that points
                             to the code after the scope (e.g., after
                             for-loop closing braces or kernel invocations).
        :param inner_stream: A `CodeIOStream` object that points
                             to the end of the inner scope code (e.g.,
                             before for-loop closing braces or end of
                             kernel).
        """
        pass

    def generate_tasklet_preamble(self, sdfg, cfg, dfg_scope, state_id, node,
                                  function_stream, callsite_stream,
                                  after_memlets_stream):
        """
        Generates code for the beginning of a tasklet. This method is
        intended to be overloaded by subclasses.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The tasklet node in the state.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param before_memlets_stream: A `CodeIOStream` object that will emit
                                      code before input memlets are generated.
        :param after_memlets_stream: A `CodeIOStream` object that will emit code
                                     after input memlets are generated.
        """
        pass

    def generate_tasklet_postamble(self, sdfg, cfg, dfg_scope, state_id, node,
                                   function_stream, before_memlets_stream,
                                   after_memlets_stream):
        """
        Generates code for the end of a tasklet. This method is intended to be
        overloaded by subclasses.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The tasklet node in the state.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param before_memlets_stream: A `CodeIOStream` object that will emit
                                      code before output memlets are generated.
        :param after_memlets_stream: A `CodeIOStream` object that will emit code
                                     after output memlets are generated.
        """
        pass

    def make_ptr_vector_cast(self, *args, **kwargs):
        return cpp.make_ptr_vector_cast(*args, **kwargs)
