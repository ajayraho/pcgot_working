
"""
pc_got_schema.py

Canonical master schema + dataset adapters for PC-GoT.

This module is intentionally conservative:
- it standardizes examples into a stable common schema
- it does NOT do reasoning, unification, or graph expansion
- it only prepares data for the later graph/compiler/orchestrator stages
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

# =========================
# CONSTANTS
# =========================

SCHEMA_VERSION = "1.0"

DATASETS = {"folio", "proofwriter", "prontoqa"}
TASK_TYPES = {"entailment", "proof", "few_shot_reasoning"}
SETTINGS = {"cwa", "owa", "natlang", "synthetic"}

NODE_TYPES = {"fact", "rule", "derived", "query"}
EDGE_TYPES = {"candidate", "applicable", "derives"}

ROLE_PREMISE = "premise"
ROLE_GOAL = "goal"
ROLE_DEMO = "demonstration"

DEFAULT_SOURCE = "unknown"


# =========================
# HELPERS
# =========================

def normalize_text(text: Any) -> Optional[str]:
    """Light text normalization only: trim + collapse whitespace."""
    if text is None:
        return None
    s = str(text).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def infer_node_kind_from_text(text: Optional[str], formal: Optional[str] = None) -> str:
    """
    Conservative heuristic for typed nodes.
    This does not perform reasoning; it only tags obvious rules/facts.
    """
    blob = " ".join(
        x for x in [
            normalize_text(text) or "",
            normalize_text(formal) or "",
        ]
        if x
    ).lower()

    rule_markers = [
        "->", "→", "⇒", " if ", " every ", " each ", " all ",
        "forall", "∀", "implies", "⊕"
    ]
    if any(m in blob for m in rule_markers):
        return "rule"
    return "fact"


def split_basic_sentences(text: Optional[str]) -> List[str]:
    """
    Very lightweight sentence splitter for PrOntoQA-style blocks.
    We keep it simple on purpose.
    """
    if not text:
        return []
    text = normalize_text(text) or ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    # If there are no sentence boundaries, keep as one chunk.
    return parts or [text]


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def json_safe(obj: Any) -> Any:
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, list):
        return [json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    return obj


# =========================
# CANONICAL DATA CLASSES
# =========================

@dataclass
class TaskInfo:
    type: Optional[str] = None
    setting: Optional[str] = None
    difficulty: Optional[str] = None
    depth: Optional[Union[int, str]] = None
    num_facts: Optional[int] = None
    num_rules: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TextUnit:
    id: str
    text: Optional[str] = None
    formal: Optional[str] = None
    role: Optional[str] = None
    kind: Optional[str] = None
    attrs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Demonstration:
    id: str
    premises: List[TextUnit] = field(default_factory=list)
    query: Optional[TextUnit] = None
    gold_steps: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InputBundle:
    premises: List[TextUnit] = field(default_factory=list)
    query: Optional[TextUnit] = None
    demonstrations: List[Demonstration] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TargetBundle:
    label: Optional[str] = None
    answer_text: Optional[str] = None
    gold_steps: List[str] = field(default_factory=list)
    proof_paths: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RepresentationBundle:
    premises_fol: List[Any] = field(default_factory=list)
    rules: List[Any] = field(default_factory=list)
    triples: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphNode:
    id: str
    type: str
    text: Optional[str] = None
    formal: Optional[str] = None
    source: Optional[str] = None
    attrs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in NODE_TYPES:
            raise ValueError(f"Invalid node type: {self.type}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEdge:
    source: str
    target: str
    type: str
    weight: Optional[float] = None
    attrs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in EDGE_TYPES:
            raise ValueError(f"Invalid edge type: {self.type}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphBundle:
    nodes: List[GraphNode] = field(default_factory=list)
    edges: List[GraphEdge] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MetadataBundle:
    source: Optional[str] = None
    story_id: Optional[Any] = None
    raw_dataset_id: Optional[str] = None
    variant: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MasterExample:
    schema_version: str = SCHEMA_VERSION
    dataset: str = ""
    example_id: str = ""
    task: TaskInfo = field(default_factory=TaskInfo)
    input: InputBundle = field(default_factory=InputBundle)
    target: TargetBundle = field(default_factory=TargetBundle)
    representations: RepresentationBundle = field(default_factory=RepresentationBundle)
    graph: GraphBundle = field(default_factory=GraphBundle)
    metadata: MetadataBundle = field(default_factory=MetadataBundle)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset": self.dataset,
            "example_id": self.example_id,
            "task": self.task.to_dict(),
            "input": self.input.to_dict(),
            "target": self.target.to_dict(),
            "representations": self.representations.to_dict(),
            "graph": self.graph.to_dict(),
            "metadata": self.metadata.to_dict(),
            "raw": json_safe(self.raw),
        }


# =========================
# ADAPTERS
# =========================

def _build_text_units_from_premises(
    premises: List[str],
    forms: Optional[List[Any]] = None,
    default_source: str = ROLE_PREMISE,
    infer_kind: bool = True,
) -> List[TextUnit]:
    units: List[TextUnit] = []
    forms = forms or []
    for i, premise in enumerate(premises):
        text = normalize_text(premise)
        formal = None
        if i < len(forms):
            formal = normalize_text(forms[i]) if forms[i] is not None else None
        kind = infer_node_kind_from_text(text, formal) if infer_kind else None
        units.append(
            TextUnit(
                id=f"p{i+1}",
                text=text,
                formal=formal,
                role=default_source,
                kind=kind,
            )
        )
    return units


def adapt_folio(example: Dict[str, Any]) -> MasterExample:
    premises = ensure_list(example.get("premises"))
    premises_fol = ensure_list(example.get("premises-FOL"))
    conclusion = normalize_text(example.get("conclusion"))
    label = example.get("label")

    input_bundle = InputBundle(
        premises=_build_text_units_from_premises(premises, premises_fol, infer_kind=True),
        query=TextUnit(
            id="q1",
            text=conclusion,
            formal=None,
            role=ROLE_GOAL,
            kind="query",
        ),
        demonstrations=[],
    )

    return MasterExample(
        schema_version=SCHEMA_VERSION,
        dataset="folio",
        example_id=str(example.get("example_id", "")),
        task=TaskInfo(
            type="entailment",
            setting="natlang",
            difficulty=None,
            depth=None,
            num_facts=len(premises),
            num_rules=None,
        ),
        input=input_bundle,
        target=TargetBundle(
            label=label,
            answer_text=conclusion,
            gold_steps=[],
            proof_paths=[],
        ),
        representations=RepresentationBundle(
            premises_fol=premises_fol,
            rules=[],
            triples=[],
        ),
        graph=GraphBundle(),
        metadata=MetadataBundle(
            source=normalize_text(example.get("source")),
            story_id=example.get("story_id"),
            raw_dataset_id=str(example.get("example_id", "")),
            variant=None,
        ),
        raw=example,
    )


def adapt_proofwriter(example: Dict[str, Any]) -> MasterExample:
    triples = example.get("triples", {}) or {}
    rules = example.get("rules", {}) or {}
    all_inferences = ensure_list(example.get("allInferences"))

    premise_units: List[TextUnit] = []
    triple_records: List[Dict[str, Any]] = []
    for k, v in triples.items():
        text = normalize_text(v.get("text"))
        formal = normalize_text(v.get("representation"))
        triple_records.append({"id": k, "text": text, "formal": formal})
        premise_units.append(
            TextUnit(
                id=k,
                text=text,
                formal=formal,
                role=ROLE_PREMISE,
                kind="fact",
            )
        )

    rule_records: List[Dict[str, Any]] = []
    rule_units: List[TextUnit] = []
    for k, v in rules.items():
        text = normalize_text(v.get("text"))
        formal = normalize_text(v.get("representation"))
        rule_records.append({"id": k, "text": text, "formal": formal})
        rule_units.append(
            TextUnit(
                id=k,
                text=text,
                formal=formal,
                role=ROLE_PREMISE,
                kind="rule",
            )
        )

    # In ProofWriter, allInferences already contains the goal(s) and gold proof structure.
    goal_text = None
    gold_steps: List[str] = []
    proof_paths = all_inferences

    if all_inferences:
        first_inf = all_inferences[0]
        goal_text = normalize_text(first_inf.get("text"))
        # keep the proof object itself in raw/proof_paths; gold_steps can be filled later if desired
        gold_steps = []

    return MasterExample(
        schema_version=SCHEMA_VERSION,
        dataset="proofwriter",
        example_id=str(example.get("id", "")),
        task=TaskInfo(
            type="proof",
            setting="natlang",
            difficulty=None,
            depth=example.get("maxD"),
            num_facts=example.get("NFact"),
            num_rules=example.get("NRule"),
        ),
        input=InputBundle(
            premises=premise_units + rule_units,
            query=TextUnit(
                id="q1",
                text=goal_text,
                formal=None,
                role=ROLE_GOAL,
                kind="query",
            ),
            demonstrations=[],
        ),
        target=TargetBundle(
            label=None,
            answer_text=goal_text,
            gold_steps=gold_steps,
            proof_paths=proof_paths,
        ),
        representations=RepresentationBundle(
            premises_fol=[],
            rules=rule_records,
            triples=triple_records,
        ),
        graph=GraphBundle(),
        metadata=MetadataBundle(
            source=None,
            story_id=None,
            raw_dataset_id=str(example.get("id", "")),
            variant=None,
        ),
        raw=example,
    )


def adapt_prontoqa_container(container: Dict[str, Any], container_id: Optional[str] = None) -> List[MasterExample]:
    """
    Convert one PrOntoQA container into one or more MasterExample objects.

    We treat the test_example as the actual target instance, and the
    in_context_example* entries as demonstrations.
    """
    test_ex = container.get("test_example")
    if not isinstance(test_ex, dict):
        return []

    demo_keys = sorted([k for k in container.keys() if k.startswith("in_context_example")])

    demonstrations: List[Demonstration] = []
    for idx, dk in enumerate(demo_keys):
        demo = container.get(dk, {})
        if not isinstance(demo, dict):
            continue
        demo_q = normalize_text(demo.get("query"))
        demo_premises_text = split_basic_sentences(demo.get("question"))
        demo_gold = ensure_list(demo.get("chain_of_thought"))
        demonstrations.append(
            Demonstration(
                id=f"demo{idx+1}",
                premises=[
                    TextUnit(
                        id=f"d{idx+1}_p{i+1}",
                        text=s,
                        formal=None,
                        role=ROLE_PREMISE,
                        kind=infer_node_kind_from_text(s, None),
                    )
                    for i, s in enumerate(demo_premises_text)
                ],
                query=TextUnit(
                    id=f"d{idx+1}_q1",
                    text=demo_q,
                    formal=None,
                    role=ROLE_GOAL,
                    kind="query",
                ),
                gold_steps=demo_gold,
                attrs={"source_key": dk},
            )
        )

    test_premises_text = split_basic_sentences(test_ex.get("question"))
    test_query = normalize_text(test_ex.get("query"))
    test_gold = ensure_list(test_ex.get("chain_of_thought"))

    ex_id = container_id or str(container.get("id") or test_ex.get("id") or "")

    return [
        MasterExample(
            schema_version=SCHEMA_VERSION,
            dataset="prontoqa",
            example_id=ex_id,
            task=TaskInfo(
                type="few_shot_reasoning",
                setting="synthetic",
                difficulty=None,
                depth=_infer_prontoqa_depth(container) or None,
                num_facts=None,
                num_rules=None,
            ),
            input=InputBundle(
                premises=[
                    TextUnit(
                        id=f"p{i+1}",
                        text=s,
                        formal=None,
                        role=ROLE_PREMISE,
                        kind=infer_node_kind_from_text(s, None),
                    )
                    for i, s in enumerate(test_premises_text)
                ],
                query=TextUnit(
                    id="q1",
                    text=test_query,
                    formal=None,
                    role=ROLE_GOAL,
                    kind="query",
                ),
                demonstrations=demonstrations,
            ),
            target=TargetBundle(
                label=None,
                answer_text=test_query,
                gold_steps=test_gold,
                proof_paths=[],
            ),
            representations=RepresentationBundle(
                premises_fol=[],
                rules=[],
                triples=[],
            ),
            graph=GraphBundle(),
            metadata=MetadataBundle(
                source=None,
                story_id=None,
                raw_dataset_id=ex_id,
                variant="prontoqa_container",
            ),
            raw=container,
        )
    ]


def _infer_prontoqa_depth(container: Dict[str, Any]) -> Optional[int]:
    """
    Try to infer a depth from the container id or metadata if present.
    """
    for key in ("maxD", "depth", "d"):
        if key in container:
            try:
                return int(container[key])
            except Exception:
                pass

    # fallback: parse from id-like strings (e.g., D3, depth-3)
    blob = json.dumps(container, ensure_ascii=False)
    m = re.search(r"(?:depth[-_ ]?)(\d+)", blob, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"\bD(\d+)\b", blob)
    if m:
        return int(m.group(1))
    return None


def adapt_example(example: Dict[str, Any], dataset: str) -> MasterExample:
    dataset = dataset.lower().strip()
    if dataset == "folio":
        return adapt_folio(example)
    if dataset == "proofwriter":
        return adapt_proofwriter(example)
    raise ValueError(f"Unsupported dataset for single-example adaptation: {dataset}")


# =========================
# SERIALIZATION / IO
# =========================

def to_jsonl_line(example: MasterExample) -> str:
    return json.dumps(example.to_dict(), ensure_ascii=False)


def save_jsonl(examples: Iterable[MasterExample], output_path: Union[str, Path]) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(to_jsonl_line(ex) + "\n")


def load_json_or_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        items = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return obj
        return [obj]
    raise ValueError(f"Unsupported file type: {path}")


def standardize_paths(paths: Iterable[Union[str, Path]], dataset: str) -> List[MasterExample]:
    all_examples: List[MasterExample] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files = list(p.rglob("*.json")) + list(p.rglob("*.jsonl"))
        else:
            files = [p]
        for file in files:
            if file.suffix.lower() == ".json":
                items = load_json_or_jsonl(file)
                for item in items:
                    if dataset.lower() == "prontoqa":
                        all_examples.extend(adapt_prontoqa_container(item, container_id=file.stem))
                    else:
                        all_examples.append(adapt_example(item, dataset))
            else:
                items = load_json_or_jsonl(file)
                for item in items:
                    all_examples.append(adapt_example(item, dataset))
    return all_examples
