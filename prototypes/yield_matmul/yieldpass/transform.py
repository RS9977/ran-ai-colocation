"""Source-to-source pass: ordinary Triton kernel -> persistent, yieldable kernel.

The pass works on the kernel's Python AST, before Triton's own compiler.  It accepts
kernels of the common "one output tile per program" form:

    def kernel(..params..):
        <prologue>              # uses tl.program_id(axis) / tl.num_programs(axis)
        for i in range(...):    # exactly one top-level loop: the reduction
            <body>
        <epilogue>              # stores the tile

and generates a kernel in which

  * each program (one per SM) takes tiles from an atomic counter (persistent form),
    with tl.program_id(axis) replaced by the tile's coordinates in the original grid;
  * the reduction loop is split into chunks of POLL iterations: an outer while loop
    over chunks and an inner, pipelinable for loop; after every chunk the stop flag is
    polled (reduced over the program so all warps agree);
  * on a stop, the loop-carried *state* (accumulators, running max/sum, ...) is saved
    to a per-program scratch area with the tile and chunk index, and the next launch
    resumes it; loop-carried *induction variables* (pointers bumped by a loop-invariant
    amount) are not saved but recomputed in closed form for the resume chunk.

Loop-carried variables are classified automatically:
  induction : every assignment in the loop is `x += <loop-invariant expr>`
  state     : anything else; its initializer in the prologue must contain a
              tl.zeros/tl.full call, which gives its shape (1-D or 2-D) and dtype.
Anything that does not fit raises UnsupportedKernel with the reason.
"""
import ast
import copy
import textwrap

POLL_HELPER = '''
@triton.jit
def _yp_poll(flag_ptr):
    # every thread reads; tl.max reduces through shared memory -> one uniform value
    f = tl.load(flag_ptr + tl.zeros([256], dtype=tl.int32), volatile=True)
    return tl.max(f, 0)
'''

NEW_PARAMS = ["_yp_counter", "_yp_done", "_yp_redo", "_yp_redo_k", "_yp_scratch", "_yp_flag",
              "_yp_n_tiles", "_yp_g0", "_yp_g1", "_yp_scratch_stride"]


class UnsupportedKernel(Exception):
    pass


def _stores(node):
    """Names written by an assignment statement (Name targets only)."""
    out = []
    if isinstance(node, ast.Assign):
        for t in node.targets:
            out += [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        if isinstance(node.target, ast.Name):
            out.append(node.target.id)
    return out


def _assigned(stmts):
    names = {}
    for s in stmts:
        for node in ast.walk(s):
            for n in _stores(node):
                names.setdefault(n, []).append(node)
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                names.setdefault(node.target.id, []).append(node)
    return names


def _loads(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _is_tl_call(node, names):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl"
            and node.func.attr in names)


class _PidRewriter(ast.NodeTransformer):
    """tl.program_id(a) -> _yp_pid{a};  tl.num_programs(a) -> _yp_grid{a}."""

    def __init__(self):
        self.axes = set()

    def visit_Call(self, node):
        self.generic_visit(node)
        if _is_tl_call(node, ("program_id", "num_programs")):
            arg = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg == "axis"), None)
            if not isinstance(arg, ast.Constant) or arg.value not in (0, 1, 2):
                raise UnsupportedKernel("program_id/num_programs axis must be a literal 0, 1 or 2")
            self.axes.add(arg.value)
            prefix = "_yp_pid" if node.func.attr == "program_id" else "_yp_grid"
            return ast.copy_location(ast.Name(id=f"{prefix}{arg.value}", ctx=ast.Load()), node)
        return node


def _range_parts(it):
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
            and not it.keywords and 1 <= len(it.args) <= 3):
        raise UnsupportedKernel("the reduction loop must be `for i in range(...)`")
    a = it.args
    if len(a) == 1:
        return ast.Constant(0), a[0], ast.Constant(1)
    if len(a) == 2:
        return a[0], a[1], ast.Constant(1)
    return a[0], a[1], a[2]


def _state_init(name, prologue):
    """Shape and dtype of a state variable, from the tl.zeros/tl.full in its initializer."""
    init = None
    for s in prologue:
        if name in _stores(s) and isinstance(s, ast.Assign):
            init = s
    if init is None:
        raise UnsupportedKernel(f"state variable {name!r} has no plain initializer before the loop")
    for node in ast.walk(init.value):
        if _is_tl_call(node, ("zeros", "full")):
            shape = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg == "shape"), None)
            dtype = next((k.value for k in node.keywords if k.arg == "dtype"), None)
            if dtype is None:
                pos = 1 if node.func.attr == "zeros" else 2
                dtype = node.args[pos] if len(node.args) > pos else None
            if not isinstance(shape, (ast.List, ast.Tuple)) or len(shape.elts) not in (1, 2):
                raise UnsupportedKernel(f"state variable {name!r}: shape must be a 1-D or 2-D list")
            if dtype is None:
                raise UnsupportedKernel(f"state variable {name!r}: dtype not found")
            return shape.elts, dtype
    raise UnsupportedKernel(f"state variable {name!r}: initializer has no tl.zeros/tl.full")


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):
        if node.id in self.mapping:
            return ast.copy_location(ast.Name(id=self.mapping[node.id], ctx=node.ctx), node)
        return node


def _src(node):
    return ast.unparse(node)


def transform_source(module_src, fn_name, *, restore="if", inner="dynamic", save=True):
    """Return (generated_source, info) for kernel `fn_name` defined in module_src.

    Code-generation variants (for measuring what costs performance):
      restore : "if"    reload saved state in a runtime branch
                "where" masked load + tl.where (no branch)
      inner   : "dynamic" one inner loop with trip count min(POLL, remaining)
                "split"   constant-trip inner loop for full chunks, dynamic remainder
      save    : False -> tile-boundary yields only (L1): the original loop is kept
                as is, and no state is saved or restored
    """
    tree = ast.parse(textwrap.dedent(module_src))
    fdef = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name),
                None)
    if fdef is None:
        raise UnsupportedKernel(f"function {fn_name!r} not found")
    fdef = copy.deepcopy(fdef)
    fdef.decorator_list = []
    body = list(fdef.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]                                  # docstring
    for node in ast.walk(fdef):
        if isinstance(node, (ast.Return, ast.Break, ast.Continue)):
            raise UnsupportedKernel("return/break/continue are not supported in the kernel body")
    loops = [i for i, s in enumerate(body) if isinstance(s, (ast.For, ast.While))]
    if len(loops) != 1 or not isinstance(body[loops[0]], ast.For):
        raise UnsupportedKernel("the kernel body must contain exactly one top-level for loop")
    li = loops[0]
    loop = body[li]
    if loop.orelse or not isinstance(loop.target, ast.Name):
        raise UnsupportedKernel("loop must have a simple target and no else")
    prologue, epilogue = body[:li], body[li + 1:]

    rw = _PidRewriter()
    prologue = [rw.visit(s) for s in prologue]
    loop = rw.visit(loop)
    epilogue = [rw.visit(s) for s in epilogue]

    start, stop, step = _range_parts(loop.iter)
    in_loop = _assigned(loop.body)
    before = set(_assigned(prologue)) | {a.arg for a in fdef.args.args}
    carried = [n for n in in_loop if n in before and n != loop.target.id]
    variant = set(in_loop) | {loop.target.id}

    induction, state = {}, {}
    for n in sorted(carried):
        nodes = in_loop[n]
        top_level = all(any(s is nd for s in loop.body) for nd in nodes)
        if top_level and all(isinstance(nd, ast.AugAssign) and isinstance(nd.op, ast.Add)
                             and not (_loads(nd.value) & variant) for nd in nodes):
            induction[n] = [nd.value for nd in nodes]
        else:
            state[n] = _state_init(n, prologue)
    if not state:
        raise UnsupportedKernel("no loop-carried state found (nothing to save on a stop)")

    if save:
        # Induction variables are rebuilt in closed form at the start of every chunk
        # (from their prologue value), so they are not carried across the chunk loop;
        # carrying pointer tensors across the outer loop defeats Triton's pipelining.
        ren = _Rename({n: f"_yp_ind_{n}" for n in induction})
        prologue = [ren.visit(st) for st in prologue]

    P = "_YP_POLL"
    lines = []
    emit = lines.append

    def offs(shape):
        if len(shape) == 1:
            return f"tl.arange(0, {_src(shape[0])})"
        return (f"tl.arange(0, {_src(shape[0])})[:, None] * {_src(shape[1])} "
                f"+ tl.arange(0, {_src(shape[1])})[None, :]")

    def size(shape):
        return " * ".join(f"({_src(e)})" for e in shape)

    base = "_yp_scratch + _yp_prog * _yp_scratch_stride"
    slots, off = {}, []
    for n, (shape, dtype) in state.items():
        slots[n] = (" + ".join(off) or "0", shape, dtype)
        off.append(size(shape))

    emit("_yp_prog = tl.program_id(0)")
    emit("_yp_zero = _yp_prog * 0")
    emit("_yp_stop = _yp_poll(_yp_flag)")
    emit("_yp_tile = _yp_zero + _yp_n_tiles")
    emit("_yp_k0 = _yp_zero")
    emit("_yp_resume = _yp_zero")
    emit("if _yp_stop == 0:")
    emit("    _yp_r = tl.load(_yp_redo + _yp_prog)")
    emit("    if _yp_r >= 0:")
    emit("        _yp_tile = _yp_r")
    emit("        _yp_k0 = tl.load(_yp_redo_k + _yp_prog)")
    emit("        _yp_resume = _yp_zero + 1")
    emit("    else:")
    emit("        _yp_tile = tl.atomic_add(_yp_counter, 1)")
    emit("while _yp_tile < _yp_n_tiles:")
    ind = "    "
    emit(ind + "_yp_pid0 = _yp_tile % _yp_g0")
    emit(ind + "_yp_pid1 = (_yp_tile // _yp_g0) % _yp_g1")
    emit(ind + "_yp_pid2 = _yp_tile // (_yp_g0 * _yp_g1)")
    emit(ind + "_yp_grid0 = _yp_g0")
    emit(ind + "_yp_grid1 = _yp_g1")
    emit(ind + "_yp_grid2 = _yp_n_tiles // (_yp_g0 * _yp_g1)")
    for s in prologue:
        emit(textwrap.indent(_src(s), ind))
    emit(ind + f"_yp_niter = tl.cdiv(({_src(stop)}) - ({_src(start)}), {_src(step)})")
    emit(ind + f"_yp_nch = tl.cdiv(_yp_niter, {P})")
    incs_src = {n: " + ".join(f"({_src(v)})" for v in incs) for n, incs in induction.items()}
    if save and restore == "if":
        emit(ind + "if _yp_resume != 0:")
        for n, (o, shape, dtype) in slots.items():
            emit(ind + f"    {n} = tl.load({base} + {o} + {offs(shape)}).to({_src(dtype)})")
    elif save:
        emit(ind + "_yp_rs = _yp_resume != 0")
        for n, (o, shape, dtype) in slots.items():
            emit(ind + f"{n} = tl.where(_yp_rs, tl.load({base} + {o} + {offs(shape)}, "
                 f"mask=_yp_rs, other=0.0).to({_src(dtype)}), {n})")
    emit(ind + "_yp_ch = _yp_k0")
    emit(ind + "_yp_go = _yp_zero + 1")
    it_expr = f"({_src(start)}) + (_yp_ch * {P} + _yp_kk) * ({_src(step)})"

    def emit_body(depth):
        emit(ind * depth + f"{loop.target.id} = {it_expr}")
        for st in loop.body:
            emit(textwrap.indent(_src(st), ind * depth))

    if not save:
        emit(ind + f"for {loop.target.id} in {_src(loop.iter)}:")
        for st in loop.body:
            emit(textwrap.indent(_src(st), ind * 2))
    else:
        emit(ind + "while (_yp_ch < _yp_nch) & (_yp_go != 0):")
        for n, inc in incs_src.items():
            emit(ind + f"    {n} = _yp_ind_{n} + ({inc}) * (_yp_ch * {P})")
        if inner == "split":
            emit(ind + f"    if (_yp_ch + 1) * {P} <= _yp_niter:")
            emit(ind + f"        for _yp_kk in range(0, {P}):")
            emit_body(4)
            emit(ind + "    else:")
            # remainder chunk: not software-pipelined, so it needs no second set of
            # shared-memory buffers next to the pipelined full-chunk loop
            emit(ind + f"        for _yp_kk in tl.range(0, _yp_niter - _yp_ch * {P}, "
                 "num_stages=1):")
            emit_body(4)
        else:
            emit(ind + f"    for _yp_kk in range(0, tl.minimum({P}, _yp_niter - _yp_ch * {P})):")
            emit_body(3)
        emit(ind + "    _yp_ch += 1")
        emit(ind + "    if _yp_ch < _yp_nch:")
        emit(ind + "        if _yp_poll(_yp_flag) != 0:")
        emit(ind + "            _yp_go = _yp_zero")
    emit(ind + "if _yp_go != 0:")
    for s in epilogue:
        emit(textwrap.indent(_src(s), ind * 2))
    emit(ind + "    if _yp_resume != 0:")
    emit(ind + "        tl.store(_yp_redo + _yp_prog, -1)")
    emit(ind + "    tl.atomic_add(_yp_done, 1)")
    emit(ind + "    _yp_resume = _yp_zero")
    emit(ind + "    _yp_k0 = _yp_zero")
    emit(ind + "    _yp_stop = _yp_poll(_yp_flag)")
    emit(ind + "    if _yp_stop == 0:")
    emit(ind + "        _yp_tile = tl.atomic_add(_yp_counter, 1)")
    emit(ind + "    else:")
    emit(ind + "        _yp_tile = _yp_zero + _yp_n_tiles")
    if save:
        emit(ind + "else:")
        for n, (o, shape, dtype) in slots.items():
            emit(ind + f"    tl.store({base} + {o} + {offs(shape)}, {n}.to(tl.float32))")
        emit(ind + "    tl.store(_yp_redo + _yp_prog, _yp_tile)")
        emit(ind + "    tl.store(_yp_redo_k + _yp_prog, _yp_ch)")
        emit(ind + "    _yp_tile = _yp_zero + _yp_n_tiles")

    params = [_src(a) for a in fdef.args.args] + NEW_PARAMS + [f"{P}: tl.constexpr"]
    if fdef.args.defaults or fdef.args.kwonlyargs or fdef.args.vararg or fdef.args.kwarg:
        raise UnsupportedKernel("defaults, *args and keyword-only parameters are not supported")
    new_name = f"{fn_name}_yieldable"
    variant_tag = f"{restore}_{inner}_{'save' if save else 'nosave'}"
    header = (f"# Generated by yieldpass.transform from {fn_name!r}. Do not edit.\n"
              "import triton\nimport triton.language as tl\n" + POLL_HELPER + "\n\n"
              f"@triton.jit\ndef {new_name}({', '.join(params)}):\n")
    src = header + textwrap.indent("\n".join(lines), "    ") + "\n"
    ast.parse(src)                                        # must be valid Python
    info = dict(kernel=new_name, induction=sorted(induction), state=list(state),
                state_shapes={n: [_src(e) for e in s[0]] for n, s in state.items()},
                scratch_stride_expr=" + ".join(off), grid_axes=sorted(rw.axes),
                loop_var=loop.target.id, variant=variant_tag)
    return src, info
