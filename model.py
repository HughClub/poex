from dataclasses import dataclass
from enum import Enum
from typing import Optional

from util import validate_poem


@dataclass
class Poem:
    """
    A poem.
    """

    volume: str
    chapter: str
    content: list[tuple[str, str]]  # (sentence, punctuation)
    author: Optional[str] = None

    def compose(self, sent_per_line: int = 2) -> str:
        match sent_per_line:
            case 0:
                oneline = " ".join(sentence for sentence, _ in self.content)
            case -1:
                oneline = "".join(sentence + punct for sentence, punct in self.content)
            case _:
                oneline = "\n".join(
                    "".join(
                        sentence + punct
                        for sentence, punct in self.content[i : i + sent_per_line]
                    )
                    for i in range(0, len(self.content), sent_per_line)
                )
        return oneline

    def show(self, sent_per_line: int = 2) -> str:
        header = f"[{self.volume}] {self.chapter}\n"
        oneline = self.compose(sent_per_line)
        return header + oneline

    def __str__(self) -> str:
        return self.compose(-1)

    def __repr__(self) -> str:
        return self.compose()

    def __eq__(self, other) -> bool:
        if not isinstance(other, Poem):
            return False
        return self.compose(0) == other.compose(0)


class State(Enum):
    """
    The state of a poem.
    """

    NOT_POEM = -1
    UNKNOWN = 0
    IS_POEM = 1


@dataclass
class SusPoem:
    """
    A poem that has been identified as suspicious.
    """

    poem: Poem
    state: State = State.UNKNOWN

    def __init__(self, poem: Poem):
        self.poem = poem

    def validate(self) -> bool:
        # Validate only the poem body; volume/chapter headers confuse the LLM.
        poem_body = "".join(sentence + punct for sentence, punct in self.poem.content)
        return validate_poem(poem_body)
