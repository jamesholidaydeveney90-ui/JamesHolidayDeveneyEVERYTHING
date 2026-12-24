"""
omnifold_sdk.gls_compiler
=========================
Patent 3 v2 6-Stage Declarative Geometric Language (`.gls`) Compiler Pipeline:
  Stage 1 : Lexer / Tokenizer
  Stage 2 : Recursive-Descent AST Parser (`motif`, `glyph`, `transform`,
            `interfere`, `chaos`, `render`, `codex` blocks) with compile-time
            guardrails (`max_depth=8`, `max_nodes=50_000`)
  Stage 3 : Symbol Resolver & HarmonicCodex Querier
  Stage 4 : Evaluator & Scene Graph Builder
  Stage 5 : Multi-Stage IR Lowering (Field IR -> Node IR -> Geometry IR -> Knot IR)
  Stage 6 : Target Code Emitter (Python or C++20)

Prototype/design software implementation demonstrating the compiler architecture
disclosed in Patent 3 v2 Sections 2.5 and 2.6.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .resonance_codex import DEFAULT_ATTRACTOR_TEMPLATE, HarmonicCodex


# ---------------------------------------------------------------------------
# Stage 1: Lexer / Tokenizer
# ---------------------------------------------------------------------------

KEYWORDS = frozenset(
    {"motif", "glyph", "transform", "interfere", "with", "chaos", "render", "codex"}
)

TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("WS", r"[ \t\r\n]+"),
    ("FLOAT", r"-?\d+\.\d+"),
    ("INT", r"-?0x[0-9a-fA-F]+|-?\d+"),
    ("STRING", r'"[^"]*"'),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("COLON", r":"),
    ("SEMI", r";"),
    ("COMMA", r","),
    ("PIPE", r"\|"),
]
_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in TOKEN_SPEC))


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


class GLSCompileError(SyntaxError):
    """Raised on lexing, parsing, or symbol-resolution errors."""


def lex_gls(source: str) -> List[Token]:
    """Stage 1: Tokenize declarative .gls source text."""
    tokens: List[Token] = []
    line = 1
    line_start = 0
    pos = 0
    while pos < len(source):
        m = _MASTER_RE.match(source, pos)
        if m is None:
            col = pos - line_start + 1
            raise GLSCompileError(f"Unexpected character {source[pos]!r} at line {line}, col {col}")
        kind = m.lastgroup
        val = m.group()
        col = pos - line_start + 1
        if kind == "WS":
            newlines = val.count("\n")
            if newlines:
                line += newlines
                line_start = m.start() + val.rfind("\n") + 1
        elif kind == "COMMENT":
            pass
        elif kind == "IDENT" and val in KEYWORDS:
            tokens.append(Token("KW", val, line, col))
        else:
            tokens.append(Token(kind or "UNKNOWN", val, line, col))
        pos = m.end()
    tokens.append(Token("EOF", "", line, pos - line_start + 1))
    return tokens


# ---------------------------------------------------------------------------
# Stage 2: Recursive-Descent AST Parser
# ---------------------------------------------------------------------------

@dataclass
class ASTNode:
    kind: str


@dataclass
class PropertyNode(ASTNode):
    key: str
    values: List[object] = field(default_factory=list)


@dataclass
class CallNode(ASTNode):
    func: str
    args: List[object] = field(default_factory=list)


@dataclass
class BlockDecl(ASTNode):
    name: Optional[str]
    secondary_name: Optional[str] = None
    properties: List[PropertyNode] = field(default_factory=list)
    calls: List[CallNode] = field(default_factory=list)


@dataclass
class ProgramNode(ASTNode):
    blocks: List[BlockDecl] = field(default_factory=list)


class GLSParser:
    """Stage 2: Recursive-descent parser enforcing depth and node count guards."""

    def __init__(self, tokens: List[Token], max_depth: int = 8, max_nodes: int = 50_000):
        self.tokens = tokens
        self.pos = 0
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.node_count = 0

    def _track_node(self) -> None:
        self.node_count += 1
        if self.node_count > self.max_nodes:
            raise GLSCompileError(f"AST node limit exceeded ({self.max_nodes}).")

    def _peek(self) -> Token:
        return self.tokens[self.pos]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _expect(self, kind: str, value: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            exp = f"{kind}({value})" if value else kind
            raise GLSCompileError(
                f"Expected {exp}, got {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
            )
        return self._advance()

    def _parse_value(self) -> object:
        tok = self._peek()
        if tok.kind == "INT":
            self._advance()
            return int(tok.value, 0)
        if tok.kind == "FLOAT":
            self._advance()
            return float(tok.value)
        if tok.kind == "STRING":
            self._advance()
            return tok.value[1:-1]
        if tok.kind in ("IDENT", "KW"):
            self._advance()
            return tok.value
        raise GLSCompileError(
            f"Expected value token, got {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
        )

    def parse(self) -> ProgramNode:
        self._track_node()
        blocks: List[BlockDecl] = []
        while self._peek().kind != "EOF":
            blocks.append(self._parse_block(depth=1))
        return ProgramNode(kind="ProgramNode", blocks=blocks)

    def _parse_block(self, depth: int) -> BlockDecl:
        if depth > self.max_depth:
            raise GLSCompileError(f"Max recursion depth exceeded ({self.max_depth}).")
        self._track_node()
        kw = self._expect("KW").value
        name: Optional[str] = None
        secondary: Optional[str] = None

        if kw in ("motif", "glyph", "transform", "render", "codex"):
            name = self._expect("IDENT").value
        elif kw == "interfere":
            name = self._expect("IDENT").value
            self._expect("KW", "with")
            secondary = self._expect("IDENT").value
        # `chaos` takes no header name

        self._expect("LBRACE")
        props: List[PropertyNode] = []
        calls: List[CallNode] = []

        while self._peek().kind != "RBRACE":
            if self._peek().kind == "EOF":
                raise GLSCompileError("Unterminated block; missing '}'.")
            ident = self._expect("IDENT")
            if self._peek().kind == "LPAREN":
                # Function call e.g. rotate(45);
                self._advance()
                args: List[object] = []
                if self._peek().kind != "RPAREN":
                    args.append(self._parse_value())
                    while self._peek().kind == "COMMA":
                        self._advance()
                        args.append(self._parse_value())
                self._expect("RPAREN")
                self._expect("SEMI")
                self._track_node()
                calls.append(CallNode(kind="CallNode", func=ident.value, args=args))
            else:
                # Property assignment e.g. base: hexagon; or resolution: 1280, 720;
                self._expect("COLON")
                vals: List[object] = [self._parse_value()]
                while self._peek().kind in ("COMMA", "PIPE"):
                    self._advance()
                    vals.append(self._parse_value())
                self._expect("SEMI")
                self._track_node()
                props.append(PropertyNode(kind="PropertyNode", key=ident.value, values=vals))

        self._expect("RBRACE")
        kind_map = {
            "motif": "MotifDecl",
            "glyph": "GlyphDecl",
            "transform": "TransformDecl",
            "interfere": "InterfereDecl",
            "chaos": "ChaosDecl",
            "render": "RenderDecl",
            "codex": "CodexDecl",
        }
        return BlockDecl(
            kind=kind_map[kw],
            name=name,
            secondary_name=secondary,
            properties=props,
            calls=calls,
        )


# ---------------------------------------------------------------------------
# Stage 3: Symbol Resolver & Codex Querier
# ---------------------------------------------------------------------------

@dataclass
class SymbolTable:
    motifs: Dict[str, BlockDecl] = field(default_factory=dict)
    glyphs: Dict[str, BlockDecl] = field(default_factory=dict)
    transforms: List[BlockDecl] = field(default_factory=list)
    interferences: List[BlockDecl] = field(default_factory=list)
    chaos_blocks: List[BlockDecl] = field(default_factory=list)
    renders: List[BlockDecl] = field(default_factory=list)
    codex_refs: Dict[str, BlockDecl] = field(default_factory=dict)
    resolved_codex_entries: Dict[str, object] = field(default_factory=dict)


def resolve_symbols(program: ProgramNode, codex: Optional[HarmonicCodex] = None) -> SymbolTable:
    """Stage 3: Resolve declared symbols and query optional HarmonicCodex."""
    sym = SymbolTable()
    for blk in program.blocks:
        if blk.kind == "MotifDecl" and blk.name:
            sym.motifs[blk.name] = blk
        elif blk.kind == "GlyphDecl" and blk.name:
            sym.glyphs[blk.name] = blk
        elif blk.kind == "TransformDecl":
            sym.transforms.append(blk)
        elif blk.kind == "InterfereDecl":
            sym.interferences.append(blk)
        elif blk.kind == "ChaosDecl":
            sym.chaos_blocks.append(blk)
        elif blk.kind == "RenderDecl":
            sym.renders.append(blk)
        elif blk.kind == "CodexDecl" and blk.name:
            sym.codex_refs[blk.name] = blk
            if codex is not None:
                entry = codex.get_by_name(blk.name)
                if entry is not None:
                    sym.resolved_codex_entries[blk.name] = entry
    return sym


# ---------------------------------------------------------------------------
# Stage 4: Evaluator & Scene Graph Builder
# ---------------------------------------------------------------------------

@dataclass
class SceneNode:
    name: str
    node_type: str
    params: Dict[str, List[object]] = field(default_factory=dict)
    transforms: List[Tuple[str, List[object]]] = field(default_factory=list)
    attractor_guard: Optional[str] = None


@dataclass
class SceneGraph:
    nodes: Dict[str, SceneNode] = field(default_factory=dict)
    edges: List[Tuple[str, str, str, float]] = field(default_factory=list)
    chaos_cfg: Dict[str, List[object]] = field(default_factory=dict)
    render_cfg: Dict[str, List[object]] = field(default_factory=dict)


def build_scene_graph(sym: SymbolTable) -> SceneGraph:
    """Stage 4: Evaluate symbols into a normalized SceneGraph."""
    sg = SceneGraph()

    for name, blk in sym.motifs.items():
        params = {p.key: p.values for p in blk.properties}
        sg.nodes[name] = SceneNode(name=name, node_type="motif", params=params)

    for name, blk in sym.glyphs.items():
        params = {p.key: p.values for p in blk.properties}
        sg.nodes[name] = SceneNode(name=name, node_type="glyph", params=params)

    for t_blk in sym.transforms:
        if t_blk.name and t_blk.name in sg.nodes:
            for c in t_blk.calls:
                sg.nodes[t_blk.name].transforms.append((c.func, c.args))

    for i_blk in sym.interferences:
        props = {p.key: p.values for p in i_blk.properties}
        mode = str(props.get("mode", ["overlap"])[0])
        threshold = float(props.get("threshold", [0.5])[0])  # type: ignore[arg-type]
        if i_blk.name and i_blk.secondary_name:
            sg.edges.append((i_blk.name, i_blk.secondary_name, mode, threshold))

    if sym.chaos_blocks:
        for p in sym.chaos_blocks[-1].properties:
            sg.chaos_cfg[p.key] = p.values
        # Mark attractor template guard when high sensitivity is requested
        sens = float(sg.chaos_cfg.get("sensitivity", [0.0])[0])  # type: ignore[arg-type]
        if sens > 0.0:
            for node in sg.nodes.values():
                node.attractor_guard = DEFAULT_ATTRACTOR_TEMPLATE

    if sym.renders:
        for p in sym.renders[-1].properties:
            sg.render_cfg[p.key] = p.values

    return sg


# ---------------------------------------------------------------------------
# Stage 5: Multi-Stage IR Lowering (Field -> Node -> Geometry -> Knot IR)
# ---------------------------------------------------------------------------

@dataclass
class FieldIR:
    entities: List[str]
    couplings: List[Tuple[str, str, str, float]]


@dataclass
class NodeIR:
    nodes: List[Dict[str, object]]
    couplings: List[Tuple[str, str, str, float]]


@dataclass
class GeometryIR:
    primitives: List[Dict[str, object]]
    interactions: List[Dict[str, object]]


@dataclass
class KnotIR:
    target: str
    resolution: Tuple[int, int]
    knot_ops: List[Dict[str, object]]
    attractor_guard: Optional[str]


def lower_to_knot_ir(
    sg: SceneGraph,
) -> Tuple[FieldIR, NodeIR, GeometryIR, KnotIR]:
    """Stage 5: Sequential lowering through Field IR -> Node IR -> Geometry IR -> Knot IR."""
    field_ir = FieldIR(entities=sorted(sg.nodes.keys()), couplings=list(sg.edges))

    node_ir = NodeIR(
        nodes=[
            {
                "name": n.name,
                "type": n.node_type,
                "params": n.params,
                "transforms": n.transforms,
                "attractor_guard": n.attractor_guard,
            }
            for n in sg.nodes.values()
        ],
        couplings=list(field_ir.couplings),
    )

    primitives = [
        {
            "id": nd["name"],
            "kind": nd["type"],
            "transform_count": len(nd["transforms"]),  # type: ignore[arg-type]
            "params": nd["params"],
        }
        for nd in node_ir.nodes
    ]
    interactions = [
        {"a": a, "b": b, "mode": mode, "threshold": thresh}
        for (a, b, mode, thresh) in node_ir.couplings
    ]
    geom_ir = GeometryIR(primitives=primitives, interactions=interactions)

    target = str(sg.render_cfg.get("target", ["python"])[0])
    res_vals = sg.render_cfg.get("resolution", [1024, 1024])
    resolution = (int(res_vals[0]), int(res_vals[1])) if len(res_vals) >= 2 else (1024, 1024)  # type: ignore[arg-type]

    knot_ops: List[Dict[str, object]] = []
    for p in geom_ir.primitives:
        knot_ops.append({"op": "EMIT_NODE", "id": p["id"], "kind": p["kind"]})
    for ix in geom_ir.interactions:
        knot_ops.append({"op": "INTERFERE", **ix})

    guard = next(
        (n.attractor_guard for n in sg.nodes.values() if n.attractor_guard), None
    )
    knot_ir = KnotIR(
        target=target,
        resolution=resolution,
        knot_ops=knot_ops,
        attractor_guard=guard,
    )
    return field_ir, node_ir, geom_ir, knot_ir


# ---------------------------------------------------------------------------
# Stage 6: Code Emitter (C++20 and Python)
# ---------------------------------------------------------------------------

def emit_cpp20(knot_ir: KnotIR) -> str:
    lines = [
        "// Auto-generated by omnifold_sdk.gls_compiler (Knot IR -> C++20)",
        "#pragma once",
        "#include <cstdint>",
        "#include <string_view>",
        "#include <vector>",
        "",
        "namespace omnifold::gls {",
        "",
        "struct KnotOp {",
        "    std::string_view op;",
        "    std::string_view label;",
        "    double threshold;",
        "};",
        "",
        f"inline constexpr int kWidth = {knot_ir.resolution[0]};",
        f"inline constexpr int kHeight = {knot_ir.resolution[1]};",
        f'inline constexpr std::string_view kAttractorGuard = "{knot_ir.attractor_guard or "none"}";',
        "",
        "inline std::vector<KnotOp> build_knot_program() {",
        "    return {",
    ]
    for op in knot_ir.knot_ops:
        label = op.get("id") or f"{op.get('a')}->{op.get('b')}:{op.get('mode')}"
        thresh = float(op.get("threshold", 0.0))  # type: ignore[arg-type]
        lines.append(f'        {{"{op["op"]}", "{label}", {thresh:.6f}}},')
    lines.extend(["    };", "}", "", "} // namespace omnifold::gls"])
    return "\n".join(lines) + "\n"


def emit_python(knot_ir: KnotIR) -> str:
    lines = [
        "# Auto-generated by omnifold_sdk.gls_compiler (Knot IR -> Python)",
        f"RESOLUTION = {knot_ir.resolution!r}",
        f"ATTRACTOR_GUARD = {knot_ir.attractor_guard!r}",
        f"KNOT_OPS = {knot_ir.knot_ops!r}",
        "",
        "def run_knot_program():",
        "    return {'resolution': RESOLUTION, 'attractor_guard': ATTRACTOR_GUARD, 'ops': KNOT_OPS}",
    ]
    return "\n".join(lines) + "\n"


@dataclass
class GLSCompileResult:
    """Complete output of the 6-stage .gls compiler pipeline."""

    tokens: List[Token]
    ast: ProgramNode
    symbols: SymbolTable
    scene_graph: SceneGraph
    field_ir: FieldIR
    node_ir: NodeIR
    geometry_ir: GeometryIR
    knot_ir: KnotIR
    emitted_code: str
    emit_target: str


def compile_gls(
    source: str,
    emit_target: str = "cpp20",
    codex: Optional[HarmonicCodex] = None,
    max_depth: int = 8,
    max_nodes: int = 50_000,
) -> GLSCompileResult:
    """Run all 6 stages of the declarative .gls compiler pipeline."""
    tokens = lex_gls(source)
    ast = GLSParser(tokens, max_depth=max_depth, max_nodes=max_nodes).parse()
    symbols = resolve_symbols(ast, codex=codex)
    sg = build_scene_graph(symbols)
    field_ir, node_ir, geom_ir, knot_ir = lower_to_knot_ir(sg)

    tgt = emit_target.lower()
    if tgt == "cpp20":
        code = emit_cpp20(knot_ir)
    elif tgt == "python":
        code = emit_python(knot_ir)
    else:
        raise ValueError(f"Unsupported emit_target {emit_target!r}; choose 'cpp20' or 'python'.")

    return GLSCompileResult(
        tokens=tokens,
        ast=ast,
        symbols=symbols,
        scene_graph=sg,
        field_ir=field_ir,
        node_ir=node_ir,
        geometry_ir=geom_ir,
        knot_ir=knot_ir,
        emitted_code=code,
        emit_target=tgt,
    )
