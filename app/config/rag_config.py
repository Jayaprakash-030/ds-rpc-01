"""Production RAG configuration."""

from dataclasses import dataclass, asdict

@dataclass
class RAGConfig:
    # Model Settings
    llm_model: str = "gpt-5.4-mini-2026-03-17"
    llm_router_model: str = "gpt-5.4-nano-2026-03-17"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.0
    max_output_tokens: int = 512
    response_style: str = "default"

    #memory settings
    max_history_turns: int = 6
    max_history_chars: int = 20_000  # older messages are cut off after this
    max_message_chars: int = 4_000  # a longer message is refused
    enable_query_rewrite: bool = True

    chunk_size: int = 1100
    chunk_overlap: int = 100
    top_k: int = 8  # passages from each of the two searches, so the AI reads 8 to 16
    hybrid_weight: float = 0.4
    min_chunk_size: int = 700
    max_chunk_size: int = 1100
    max_context_chars: int = 0
    max_doc_chars: int = 0
    
    # Evaluation Settings
    eval_judge_model: str = "gpt-5.4-mini-2026-03-17"
    
    def to_dict(self):
        """Converts config to a dictionary for MLflow logging."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Creates a config instance from a dictionary."""
        return cls(**data)
