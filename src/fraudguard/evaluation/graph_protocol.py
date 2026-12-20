"""Graph snapshot boundary checks; no graph features or GNN are computed."""

from dataclasses import dataclass
from datetime import datetime

from fraudguard.contracts.transaction import normalize_utc


@dataclass(frozen=True)
class GraphNodeObservation:
    bank_namespace: str
    node_token: str
    features_available_at: datetime


@dataclass(frozen=True)
class GraphEdgeObservation:
    bank_namespace: str
    transaction_id: str
    source_token: str
    destination_token: str
    event_time: datetime
    available_at: datetime


@dataclass(frozen=True)
class GraphSnapshot:
    bank_namespace: str
    cutoff: datetime
    nodes: tuple[GraphNodeObservation, ...]
    edges: tuple[GraphEdgeObservation, ...]

    def __post_init__(self) -> None:
        cutoff = normalize_utc(self.cutoff)
        object.__setattr__(self, "cutoff", cutoff)
        node_tokens: set[str] = set()
        for node in self.nodes:
            if node.bank_namespace != self.bank_namespace:
                raise ValueError("Cross-tenant graph node")
            if normalize_utc(node.features_available_at) > cutoff:
                raise ValueError("Future node features in graph snapshot")
            if node.node_token in node_tokens:
                raise ValueError("Duplicate graph node")
            node_tokens.add(node.node_token)
        edge_ids: set[str] = set()
        for edge in self.edges:
            if edge.bank_namespace != self.bank_namespace:
                raise ValueError("Cross-tenant graph edge")
            if edge.transaction_id in edge_ids:
                raise ValueError("Duplicate graph edge")
            if (normalize_utc(edge.event_time) > cutoff
                or normalize_utc(edge.available_at) > cutoff):
                raise ValueError("Future edge in graph snapshot")
            if edge.source_token not in node_tokens or edge.destination_token not in node_tokens:
                raise ValueError("Graph edge endpoint missing from snapshot")
            edge_ids.add(edge.transaction_id)


def validate_inductive_nodes(
    training: GraphSnapshot, evaluation: GraphSnapshot, new_node_tokens: tuple[str, ...]
) -> None:
    """New inductive nodes cannot already occur in the training snapshot."""
    if training.bank_namespace != evaluation.bank_namespace or training.cutoff >= evaluation.cutoff:
        raise ValueError("Invalid temporal or tenant graph sequence")
    training_nodes = {node.node_token for node in training.nodes}
    evaluation_nodes = {node.node_token for node in evaluation.nodes}
    if any(token in training_nodes or token not in evaluation_nodes for token in new_node_tokens):
        raise ValueError("Inductive node contamination")
