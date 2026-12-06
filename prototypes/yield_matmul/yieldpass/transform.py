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
    to a scratch slot and the tile is handed over through the launch's pool of saved
    tiles; any program of the launch (or of a later launch of the same work) resumes
    it; loop-carried *induction variables* (pointers bumped by a loop-invariant amount)
    are not saved but recomputed in closed form for the resume chunk.

Stopping can be global or partial (per SM).  The stop flag holds 0 (run), 1 (every
program stops) or 2 (only programs on SMs set in a per-SM mask stop).  With a partial
stop the other programs keep going: they take saved tiles before fresh ones and, once
the tile counter is exhausted, wait for the launch's last tiles, so a launch always
completes on the SMs it still has.  More programs can join a running launch at any
time (a "rejoin" launch on another stream): they take tiles from the same pool.

Loop-carried variables are classified automatically:
  induction : every assignment in the loop is `x += <loop-invariant expr>`
  state     : anything else; its initializer in the prologue must contain a
              tl.zeros/tl.full call, which gives its shape (1-D or 2-D) and dtype.
Anything that does not fit raises UnsupportedKernel with the reason.
"""
import ast
import copy
import textwrap

# Control block of one launch (int32): [tile counter, tiles done, saved tiles pending,
# live programs, programs arrived, claim tickets, 2 unused, pending tile + 1 per slot (0 = empty) x
# NSLOT, chunk index per slot x NSLOT].
# The live and arrival counts keep a partial stop from emptying the launch that is
# ordered on the stream: a program of that launch stopped by the SM mask leaves only
# if another program of it is alive or still to arrive (the launch, and its
# relaunches after global stops, expect _yp_expect arrivals in all).  So the last one
# stays, and the launch cannot end (and let the next op start) while tiles remain.
# Programs of rejoin launches (_yp_aux = 1) are not counted and may always leave: they
# are extra hands, the stream does not wait for them.
# Slots (int32, shared by all launches): busy flag per scratch slot x NSLOT, a counter
# used to pick the first slot to try, and a count of programs that stayed (diagnostic).
NSLOT = 512
HDR = 8
CTRL_WORDS = HDR + 2 * NSLOT

POLL_HELPER = '''
@triton.jit
def _yp_rd(ptr):
    # uniform volatile read: every thread loads, tl.max reduces through shared memory
    # -> one value for the whole program (no warp sees a different value)
    return tl.max(tl.load(ptr + tl.zeros([128], dtype=tl.int32), volatile=True), 0)


@triton.jit
def _yp_smid():
    z = tl.zeros([128], dtype=tl.int32)
    return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [z], dtype=tl.int32,
                                     is_pure=True, pack=1)


@triton.jit
def _yp_clock():
    z = tl.zeros([128], dtype=tl.int32)
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [z],
                                  dtype=tl.int64, is_pure=False, pack=1)
    return tl.min(t, 0)


@triton.jit
def _yp_poll(flag_ptr, mask_ptr):
    # flag 0: run; 1: every program stops; 2: programs on SMs set in the mask stop.
    # Returns 0 (run), 1 (global stop) or 2 (this SM is in the mask)
    f = tl.max(tl.load(flag_ptr + tl.zeros([256], dtype=tl.int32), volatile=True), 0)
    if f == 2:
        f = 2 * tl.max(tl.load(mask_ptr + _yp_smid(), volatile=True), 0)
    return f


@triton.jit
def _yp_leave(ctrl, slots, aux, expect, NSLOT: tl.constexpr):
    """A program stopped by the mask asks to leave: 1 if it may (a rejoin program, or
    another program of the stream-ordered launch is alive or still to arrive), else 0
    and it stays (and ignores the mask from then on)."""
    ok = aux * 0 + 1
    if aux == 0:
        left = tl.atomic_add(ctrl + 3, -1)
        if left == 1:
            if _yp_rd(ctrl + 4) >= expect:
                tl.atomic_add(ctrl + 3, 1)
                tl.atomic_add(slots + NSLOT + 1, 1)
                ok = ok * 0
    return ok


@triton.jit
def _yp_next(ctrl, slots, flag_ptr, mask_ptr, n_tiles, stay, aux, expect, NSLOT: tl.constexpr,
             SAVE: tl.constexpr):
    """The next tile for this program: a saved partial tile first (SAVE), then a fresh
    one.  Once the counter is exhausted, wait until every tile of the launch is done:
    a program stopped by the SM mask may still hand its tile over, and a program of a
    rejoin launch may still be finishing one; the next op must not start before.  Returns
    (tile, chunk to resume at, scratch slot, resume, stay, gone); tile == n_tiles means
    exit, gone == 1 that the live count was already decremented."""
    tile = n_tiles + tl.program_id(0) * 0
    k0 = tile * 0
    slot = tile * 0
    resume = tile * 0
    gone = k0
    look = k0 + 1
    while look != 0:
        p = _yp_poll(flag_ptr, mask_ptr)
        if p == 1:
            look = look * 0
        elif (p == 2) & (stay == 0):
            if _yp_leave(ctrl, slots, aux, expect, NSLOT) != 0:
                gone = look
                look = look * 0
            else:
                stay = look
        else:
            npend = look * 0
            if SAVE:
                npend = _yp_rd(ctrl + 2)
            if npend > 0:
                # programs that look at the same time must not all race for the same
                # entry (with argmax they did, and a resume after a stop with one saved
                # tile per SM became ~1 claim per round): each takes a ticket and
                # tries the ticket-th pending entry
                v = tl.load(ctrl + 8 + tl.arange(0, NSLOT), volatile=True)
                has = (v > 0).to(tl.int32)
                cnt = tl.sum(has, 0)
                if cnt > 0:
                    t = tl.atomic_add(ctrl + 5, 1) % cnt
                    sel = has * (tl.cumsum(has, 0) == t + 1).to(tl.int32)
                    i = tl.argmax(sel, 0)
                    vm = tl.sum(v * sel, 0)
                    if tl.atomic_cas(ctrl + 8 + i, vm, 0) == vm:
                        tile = vm - 1
                        k0 = _yp_rd(ctrl + 8 + NSLOT + i)
                        slot = i
                        resume = look
                        tl.atomic_add(ctrl + 2, -1)
                        look = look * 0
            else:
                if _yp_rd(ctrl) < n_tiles:
                    t = tl.atomic_add(ctrl, 1)
                    if t < n_tiles:
                        tile = t
                        look = look * 0
                else:
                    if _yp_rd(ctrl + 1) >= n_tiles:
                        look = look * 0
    return tile, k0, slot, resume, stay, gone
'''

NEW_PARAMS = ["_yp_ctrl", "_yp_slots", "_yp_scratch", "_yp_flag", "_yp_mask", "_yp_trace",
              "_yp_n_tiles", "_yp_g0", "_yp_g1", "_yp_scratch_stride", "_yp_aux", "_yp_expect"]
CONSTEXPR_PARAMS = ["_YP_POLL", "_YP_NSLOT", "_YP_TRACE"]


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

    base = "_yp_scratch + _yp_slot * _yp_scratch_stride"
    sbase = "_yp_scratch + _yp_s * _yp_scratch_stride"
    slots, off = {}, []
    for n, (shape, dtype) in state.items():
        slots[n] = (" + ".join(off) or "0", shape, dtype)
        off.append(size(shape))

    nxt = (f"_yp_tile, _yp_k0, _yp_slot, _yp_resume, _yp_stay, _yp_gone = _yp_next("
           f"_yp_ctrl, _yp_slots, _yp_flag, _yp_mask, _yp_n_tiles, _yp_stay, _yp_aux, "
           f"_yp_expect, _YP_NSLOT, {int(save)})")
    emit("_yp_zero = tl.program_id(0) * 0")
    emit("_yp_ntd = _yp_zero")
    emit("_yp_saved = _yp_zero")
    emit("_yp_stay = _yp_zero")
    emit("if _yp_aux == 0:                               # live, then arrived")
    emit("    tl.atomic_add(_yp_ctrl + 3, 1)")
    emit("    tl.atomic_add(_yp_ctrl + 4, 1)")
    emit("if _YP_TRACE:")
    emit("    _yp_t0 = _yp_clock()")
    emit(nxt)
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
    # restored state is read past L1 (another SM wrote it); the slot is released once
    # every thread has read it
    if save and restore == "if":
        emit(ind + "if _yp_resume != 0:")
        for n, (o, shape, dtype) in slots.items():
            emit(ind + f"    {n} = tl.load({base} + {o} + {offs(shape)}, "
                 f"cache_modifier=\".cg\").to({_src(dtype)})")
        emit(ind + "    tl.debug_barrier()")
        emit(ind + "    tl.atomic_xchg(_yp_slots + _yp_slot, 0)")
    elif save:
        emit(ind + "_yp_rs = _yp_resume != 0")
        for n, (o, shape, dtype) in slots.items():
            emit(ind + f"{n} = tl.where(_yp_rs, tl.load({base} + {o} + {offs(shape)}, "
                 f"mask=_yp_rs, other=0.0, cache_modifier=\".cg\").to({_src(dtype)}), {n})")
        emit(ind + "if _yp_resume != 0:")
        emit(ind + "    tl.debug_barrier()")
        emit(ind + "    tl.atomic_xchg(_yp_slots + _yp_slot, 0)")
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
        emit(ind + "        _yp_p = _yp_poll(_yp_flag, _yp_mask)")
        emit(ind + "        if _yp_p == 1:")
        emit(ind + "            _yp_go = _yp_zero")
        emit(ind + "        elif (_yp_p == 2) & (_yp_stay == 0):")
        emit(ind + "            if _yp_leave(_yp_ctrl, _yp_slots, _yp_aux, _yp_expect,")
        emit(ind + "                         _YP_NSLOT) != 0:")
        emit(ind + "                _yp_gone = _yp_zero + 1")
        emit(ind + "                _yp_go = _yp_zero")
        emit(ind + "            else:")
        emit(ind + "                _yp_stay = _yp_zero + 1")
    emit(ind + "if _yp_go != 0:")
    for s in epilogue:
        emit(textwrap.indent(_src(s), ind * 2))
    # a tile may be finished by a program of another kernel (a rejoin): every thread's
    # stores must be visible before the count that lets the next op start
    emit(ind + "    tl.debug_barrier()")
    emit(ind + "    tl.atomic_add(_yp_ctrl + 1, 1)")
    emit(ind + "    _yp_ntd += 1")
    emit(ind + "    " + nxt)
    if save:
        # stopped mid-tile: reserve a free scratch slot, save the state there, then
        # publish (tile, chunk) in the launch's pool; the barrier orders every
        # thread's state stores before the publishing atomic
        emit(ind + "else:")
        emit(ind + "    _yp_s = tl.atomic_add(_yp_slots + _YP_NSLOT, 1) % _YP_NSLOT")
        emit(ind + "    _yp_c = tl.atomic_cas(_yp_slots + _yp_s, 0, 1)")
        emit(ind + "    while _yp_c != 0:")
        emit(ind + "        _yp_s = (_yp_s + 1) % _YP_NSLOT")
        emit(ind + "        _yp_c = tl.atomic_cas(_yp_slots + _yp_s, 0, 1)")
        for n, (o, shape, dtype) in slots.items():
            emit(ind + f"    tl.store({sbase} + {o} + {offs(shape)}, {n}.to(tl.float32))")
        emit(ind + "    tl.store(_yp_ctrl + 8 + _YP_NSLOT + _yp_s, _yp_ch)")
        emit(ind + "    tl.debug_barrier()")
        emit(ind + "    tl.atomic_xchg(_yp_ctrl + 8 + _yp_s, _yp_tile + 1)")
        emit(ind + "    tl.atomic_add(_yp_ctrl + 2, 1)")
        emit(ind + "    _yp_saved = _yp_zero + 1")
        emit(ind + "    _yp_tile = _yp_zero + _yp_n_tiles")
    emit("if (_yp_gone == 0) & (_yp_aux == 0):")
    emit("    tl.atomic_add(_yp_ctrl + 3, -1)")
    # optional trace, one row per program: SM id, start and end (%globaltimer, ns),
    # 4 * tiles finished + 2 * (stayed despite the mask) + (saved a partial tile)
    emit("if _YP_TRACE:")
    emit("    _yp_t1 = _yp_clock()")
    emit("    _yp_ti = tl.atomic_add(_yp_trace, 1)")
    emit("    _yp_tr = _yp_trace + 8 + _yp_ti * 4")
    emit("    tl.store(_yp_tr, tl.max(_yp_smid(), 0).to(tl.int64))")
    emit("    tl.store(_yp_tr + 1, _yp_t0)")
    emit("    tl.store(_yp_tr + 2, _yp_t1)")
    emit("    tl.store(_yp_tr + 3, (_yp_ntd * 4 + _yp_stay * 2 + _yp_saved).to(tl.int64))")

    params = ([_src(a) for a in fdef.args.args] + NEW_PARAMS
              + [f"{c}: tl.constexpr" for c in CONSTEXPR_PARAMS])
    if fdef.args.defaults or fdef.args.kwonlyargs or fdef.args.vararg or fdef.args.kwarg:
        raise UnsupportedKernel("defaults, *args and keyword-only parameters are not supported")
    new_name = f"{fn_name}_yieldable"
    variant_tag = f"{restore}_{inner}_{'save' if save else 'nosave'}"
    header = (f"# Generated by yieldpass.transform from {fn_name!r}. Do not edit.\n"
              "import triton\nimport triton.language as tl\n" + POLL_HELPER + "\n\n"
              # _yp_aux is 0 or 1: unspecialized, so a rejoin launch uses the same
              # compiled kernel (no compile or module load in the middle of a run)
              f"@triton.jit(do_not_specialize=[\"_yp_aux\", \"_yp_expect\"])\ndef {new_name}"
              f"({', '.join(params)}):\n")
    src = header + textwrap.indent("\n".join(lines), "    ") + "\n"
    ast.parse(src)                                        # must be valid Python
    info = dict(kernel=new_name, induction=sorted(induction), state=list(state),
                state_shapes={n: [_src(e) for e in s[0]] for n, s in state.items()},
                scratch_stride_expr=" + ".join(off), grid_axes=sorted(rw.axes),
                loop_var=loop.target.id, variant=variant_tag)
    return src, info
